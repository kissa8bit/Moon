#include "attachments.h"

#include "device.h"
#include "operations.h"
#include "vkdefault.h"
#include "memory.h"

namespace moon::utils {

namespace {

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

Attachments::Attachments(const PhysicalDevice& physicalDevice, const utils::ImageInfo& imageInfo, const ImageDescription& description, std::vector<SpareMemory>* spare)
    : imageInfo(imageInfo), imageFormat(image::formatOf(description.format, physicalDevice))
{
    const bool isDepth = description.format == Format::depth || description.format == Format::depthStencil;
    if (isDepth) {
        imageClearValue.depthStencil = { 1.0f, 0 };
    } else {
        const auto& [r, g, b, a] = description.clearColor;
        imageClearValue.color = { { r, g, b, a } };
    }

    const auto& device = physicalDevice.device();
    const VkExtent3D extent{ imageInfo.extent.width, imageInfo.extent.height, 1 };
    const auto usage = toVulkan(description.uses, isDepth);
    const auto aspect = isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

    instances.resize(imageInfo.count);
    for (size_t i = 0; i < instances.size(); i++) {
        auto& [image, imageView] = instances[i];
        image = utils::vkDefault::Image(physicalDevice, device, 0, extent, 1, 1, imageFormat, VK_IMAGE_LAYOUT_UNDEFINED, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, spare && i < spare->size() ? &spare->at(i) : nullptr);
        imageView = utils::vkDefault::ImageView(device, image, VK_IMAGE_VIEW_TYPE_2D, imageFormat, aspect, 1, 0, 1);
        Memory::instance().nameMemory(image, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", attachments::create, instance " + std::to_string(i));
    }
    imageSampler = utils::vkDefault::Sampler(device, samplerOf(physicalDevice, imageFormat, description.outside));
}

}
