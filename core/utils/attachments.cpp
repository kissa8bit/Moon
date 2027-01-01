#include "attachments.h"

#include "operations.h"
#include "vkdefault.h"
#include "memory.h"
#include "texture.h"

#include <algorithm>

namespace moon::utils {

namespace {

VkFormat toVulkan(Format format, VkPhysicalDevice physicalDevice) {
    switch (format) {
        case Format::r8: return VK_FORMAT_R8_UNORM;
        case Format::rgba8: return VK_FORMAT_R8G8B8A8_UNORM;
        case Format::rgba8Srgb: return VK_FORMAT_R8G8B8A8_SRGB;
        case Format::bgra8Srgb: return VK_FORMAT_B8G8R8A8_SRGB;
        case Format::rgba16Float: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case Format::rgba32Float: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case Format::depth: return image::depthFormat;
        case Format::depthStencil: return image::depthStencilFormat(physicalDevice);
    }
    return VK_FORMAT_UNDEFINED;
}

VkImageUsageFlags toVulkan(const ImageUses& uses, bool isDepth) {
    VkImageUsageFlags flags = 0;
    for (const auto use : uses) {
        switch (use) {
            case ImageUse::drawn: flags |= isDepth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; break;
            case ImageUse::read: flags |= VK_IMAGE_USAGE_SAMPLED_BIT; break;
            case ImageUse::input: flags |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT; break;
            case ImageUse::written: flags |= VK_IMAGE_USAGE_STORAGE_BIT; break;
            case ImageUse::copySource: flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT; break;
            case ImageUse::copyTarget: flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT; break;
        }
    }
    return flags;
}

VkSamplerCreateInfo samplerOf(VkPhysicalDevice physicalDevice, VkFormat format, Outside outside) {
    auto info = vkDefault::sampler();
    if (outside == Outside::edge) {
        info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }

    // Phones often can't filter float32 and depth formats: sampling them LINEAR is undefined there.
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &properties);
    if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
        info.magFilter = VK_FILTER_NEAREST;
        info.minFilter = VK_FILTER_NEAREST;
        info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    }
    return info;
}

}

Attachments::Attachments(Attachments&& other) noexcept {
    swap(other);
}

Attachments& Attachments::operator=(Attachments&& other) noexcept {
    swap(other);
    return *this;
}

void Attachments::swap(Attachments& other) noexcept {
    std::swap(instances, other.instances);
    std::swap(imageSampler, other.imageSampler);
    std::swap(imageInfo, other.imageInfo);
    std::swap(imageFormat, other.imageFormat);
    std::swap(imageClearValue, other.imageClearValue);
}

Attachments::Attachments(const PhysicalDevice& physicalDevice, const utils::vkDefault::ImageInfo& imageInfo, const ImageDescription& description, std::vector<SpareMemory>* spare)
    : imageInfo(imageInfo), imageFormat(toVulkan(description.format, physicalDevice))
{
    const bool isDepth = description.format == Format::depth || description.format == Format::depthStencil;
    if (isDepth) {
        imageClearValue.depthStencil = { 1.0f, 0 };
    } else {
        const auto& [r, g, b, a] = description.clearColor;
        imageClearValue.color = { { r, g, b, a } };
    }

    const auto& device = physicalDevice.device();
    const VkExtent3D extent{ imageInfo.Extent.width, imageInfo.Extent.height, 1 };
    const auto usage = toVulkan(description.uses, isDepth);
    const auto aspect = isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

    instances.resize(imageInfo.Count);
    for (size_t i = 0; i < instances.size(); i++) {
        auto& [image, imageView] = instances[i];
        image = utils::vkDefault::Image(physicalDevice, device, 0, extent, 1, 1, imageFormat, VK_IMAGE_LAYOUT_UNDEFINED, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, spare && i < spare->size() ? &spare->at(i) : nullptr);
        imageView = utils::vkDefault::ImageView(device, image, VK_IMAGE_VIEW_TYPE_2D, imageFormat, aspect, 1, 0, 1);
        Memory::instance().nameMemory(image, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", attachments::create, instance " + std::to_string(i));
    }
    imageSampler = utils::vkDefault::Sampler(device, samplerOf(physicalDevice, imageFormat, description.outside));
}

AttachmentsDatabase::AttachmentsDatabase(const utils::ImageName& emptyTextureId, Texture* emptyTexture)
{
    defaultEmptyTexture = emptyTextureId;
    emptyTexturesMap[emptyTextureId] = emptyTexture;
}

void AttachmentsDatabase::destroy(){
    attachmentsMap.clear();
    emptyTexturesMap.clear();
    defaultEmptyTexture.clear();
}

bool AttachmentsDatabase::addEmptyTexture(const utils::ImageName& id, Texture* emptyTexture){
    if(emptyTexturesMap.count(id) > 0) return false;
    if(defaultEmptyTexture.empty()) defaultEmptyTexture = id;

    emptyTexturesMap[id] = emptyTexture;
    return true;
}

bool AttachmentsDatabase::addAttachmentData(const utils::AttachmentName& id, const Attachments* pImages){
    if(attachmentsMap.count(id) > 0) return false;

    attachmentsMap[id] = pImages;
    return true;
}

const Attachments* AttachmentsDatabase::get(const utils::AttachmentName& id) const{
    auto it = attachmentsMap.find(id);
    return it != attachmentsMap.end() ? it->second : nullptr;
}

std::vector<SpareMemory> AttachmentsDatabase::memoryOf(const std::vector<utils::AttachmentName>& ids) const {
    std::vector<SpareMemory> memory;
    for (const auto& id : ids) {
        const auto images = get(id);
        if (!CHECK_M(images, "[ AttachmentsDatabase::memoryOf ] there are no images " + id.get())) continue;

        memory.resize(std::max<size_t>(memory.size(), images->count()));
        for (size_t i = 0; i < images->count(); i++) memory[i].add(images->room(i));
    }
    return memory;
}

const Texture* AttachmentsDatabase::getEmpty(const utils::ImageName& id) const {
    const auto texid = id.empty() ? defaultEmptyTexture : id;
    auto it = emptyTexturesMap.find(texid);
    return it != emptyTexturesMap.end() ? it->second : nullptr;
}

VkImageView AttachmentsDatabase::imageView(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId) const {
    const Texture* emptyTexture = getEmpty(emptyTextureId ? *emptyTextureId : utils::ImageName());
    const auto attachment = get(id);
    if (attachment) {
        return attachment->imageView(imageIndex);
    }
    if (emptyTexture) {
        return emptyTexture->imageView();
    }
    return VK_NULL_HANDLE;
}

VkSampler AttachmentsDatabase::sampler(const utils::AttachmentName& id, const std::optional<utils::ImageName>& emptyTextureId) const {
    const Texture* emptyTexture = getEmpty(emptyTextureId ? *emptyTextureId : utils::ImageName());
    const auto attachment = get(id);
    if (attachment) {
        return attachment->sampler();
    }
    if (emptyTexture) {
        return emptyTexture->sampler();
    }
    return VK_NULL_HANDLE;
}

ShaderResource AttachmentsDatabase::resource(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId) const {
    return { imageView(id, imageIndex, emptyTextureId), sampler(id, emptyTextureId) };
}

ShaderResource AttachmentsDatabase::emptyResource(const utils::ImageName& id) const {
    const Texture* empty = getEmpty(id);
    return empty ? ShaderResource(*empty) : ShaderResource(VK_NULL_HANDLE, VK_NULL_HANDLE);
}

}
