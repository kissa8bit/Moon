#include "texture.h"

#include "operations.h"
#include "memory.h"

#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#endif

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace moon::utils {

namespace {

constexpr size_t cubeFaces = 6;

VkFilter vulkanOf(TextureSampler::Filter filter) {
    return filter == TextureSampler::Filter::nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

VkSamplerAddressMode vulkanOf(TextureSampler::AddressMode mode) {
    switch (mode) {
        case TextureSampler::AddressMode::mirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case TextureSampler::AddressMode::clampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

VkSamplerCreateInfo vulkanOf(const TextureSampler& sampler) {
    auto info = vkDefault::sampler();
        info.magFilter = vulkanOf(sampler.magFilter);
        info.minFilter = vulkanOf(sampler.minFilter);
        info.addressModeU = vulkanOf(sampler.addressModeU);
        info.addressModeV = vulkanOf(sampler.addressModeV);
        info.addressModeW = vulkanOf(sampler.addressModeW);
    return info;
}

// read from a file, four bytes for each pixel
struct Picture {
    Extent extent;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels{ nullptr, &stbi_image_free };

    explicit Picture(const std::filesystem::path& path) {
        int width = 0, height = 0, channels = 0;
        pixels.reset(stbi_load(path.string().c_str(), &width, &height, &channels, STBI_rgb_alpha));
        if (!pixels) throw std::runtime_error("[ Texture ] failed to load " + path.string());
        extent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height) };
    }
};

uint32_t pixelOf(Texture::EmptyType type) {
    switch (type) {
        case Texture::EmptyType::White: return 0xffffffff;
        case Texture::EmptyType::Transparent: return 0x00000000;
        default: return 0xff000000;
    }
}

}

void Texture::create(
        const PhysicalDevice&           physicalDevice,
        const CommandBuffer&            commandBuffer,
        Extent                          extent,
        const std::vector<const void*>& pictures,
        Format                          format,
        const TextureSampler&           sampler,
        std::optional<uint32_t>         mipLevels)
{
    const auto [width, height] = extent;
    CHECK_M(width > 0 && height > 0, std::string("[ Texture::create ] the size must be > 0"));
    CHECK_M(format == Format::rgba8 || format == Format::rgba8Srgb, std::string("[ Texture::create ] a pixel must take four bytes"));

    const auto place = std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", Texture::create";
    const auto layers = static_cast<uint32_t>(pictures.size());
    const size_t pictureSize = size_t(4) * width * height;
    cache = Buffer(physicalDevice, layers * pictureSize, Buffer::copySource, Buffer::Place::host);
    Memory::instance().nameMemory(cache, place + ", cache");
    for (size_t i = 0; i < pictures.size(); i++) cache.copy(pictures[i], i * pictureSize, pictureSize);

    const auto& device = physicalDevice.device();
    const bool isCube = pictures.size() == cubeFaces;
    const VkFormat vulkanFormat = image::formatOf(format, physicalDevice);
    const VkExtent3D size{ width, height, 1 };
    const uint32_t levels = mipLevels.value_or(static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(std::max(width, height))))) + 1);

    image = utils::vkDefault::Image(physicalDevice,
                                    device,
                                    isCube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0,
                                    size,
                                    layers,
                                    levels,
                                    vulkanFormat,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (levels > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0),
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Memory::instance().nameMemory(image, place + ", image");

    commandBuffer.transition({ { image, ImageState::unknown, ImageState::copyTarget } });
    texture::copy(commandBuffer, cache, image, size, layers);
    if (levels == 1) {
        commandBuffer.transition({ { image, ImageState::copyTarget, ImageState::read } });
    } else {
        texture::generateMipmaps(physicalDevice, commandBuffer, image, vulkanFormat, width, height, levels, 0, layers);
    }

    view = utils::vkDefault::ImageView(device, image, isCube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D, vulkanFormat, VK_IMAGE_ASPECT_COLOR_BIT, levels, 0, layers);
    textureSampler = utils::vkDefault::Sampler(device, vulkanOf(sampler));
}

Texture::Texture(
        const PhysicalDevice&           device,
        const CommandBuffer&            commandBuffer,
        Extent                          extent,
        const void*                     pixels,
        Format                          format,
        const TextureSampler&           sampler,
        std::optional<uint32_t>         mipLevels)
{
    create(device, commandBuffer, extent, { pixels }, format, sampler, mipLevels);
}

Texture::Texture(
        const std::filesystem::path&    path,
        const PhysicalDevice&           device,
        const CommandBuffer&            commandBuffer,
        Format                          format,
        const TextureSampler&           sampler,
        std::optional<uint32_t>         mipLevels)
{
    const Picture picture(path);
    create(device, commandBuffer, picture.extent, { picture.pixels.get() }, format, sampler, mipLevels);
}

void Texture::destroyCache() { cache = Buffer(); }

VkImageView Texture::imageView() const { return view; }
VkSampler Texture::sampler() const { return textureSampler; }

Texture Texture::createEmpty(const PhysicalDevice& device, const CommandPool& commandPool, EmptyType type) {
    Texture texture;
    commandPool.submitOnce([&](const CommandBuffer& commandBuffer) { texture = createEmpty(device, commandBuffer, type); });
    texture.destroyCache();
    return texture;
}

Texture Texture::createEmpty(const PhysicalDevice& device, const CommandBuffer& commandBuffer, EmptyType type) {
    const uint32_t pixel = pixelOf(type);
    return Texture(device, commandBuffer, { 1, 1 }, &pixel);
}

CubeTexture::CubeTexture(
        const PhysicalDevice&           device,
        const CommandBuffer&            commandBuffer,
        Extent                          extent,
        const std::vector<const void*>& faces,
        Format                          format,
        const TextureSampler&           sampler,
        std::optional<uint32_t>         mipLevels)
{
    CHECK_M(faces.size() == cubeFaces, std::string("[ CubeTexture::CubeTexture ] must be 6 images"));
    create(device, commandBuffer, extent, faces, format, sampler, mipLevels);
}

CubeTexture::CubeTexture(
        const Paths&                    paths,
        const PhysicalDevice&           device,
        const CommandBuffer&            commandBuffer,
        Format                          format,
        const TextureSampler&           sampler,
        std::optional<uint32_t>         mipLevels)
{
    CHECK_M(paths.size() == cubeFaces, std::string("[ CubeTexture::CubeTexture ] must be 6 images"));

    std::vector<Picture> pictures;
    std::vector<const void*> faces;
    for (const auto& path : paths) {
        const auto& [extent, pixels] = pictures.emplace_back(path);
        const auto& first = pictures.front().extent;
        CHECK_M(extent.width == first.width && extent.height == first.height, std::string("[ CubeTexture::CubeTexture ] images must be same size"));
        faces.push_back(pixels.get());
    }
    create(device, commandBuffer, pictures.front().extent, faces, format, sampler, mipLevels);
}

CubeTexture CubeTexture::createEmpty(const PhysicalDevice& device, const CommandPool& commandPool, EmptyType type) {
    CubeTexture texture;
    commandPool.submitOnce([&](const CommandBuffer& commandBuffer) { texture = createEmpty(device, commandBuffer, type); });
    texture.destroyCache();
    return texture;
}

CubeTexture CubeTexture::createEmpty(const PhysicalDevice& device, const CommandBuffer& commandBuffer, EmptyType type) {
    const uint32_t pixel = pixelOf(type);
    return CubeTexture(device, commandBuffer, { 1, 1 }, std::vector<const void*>(cubeFaces, &pixel));
}

}
