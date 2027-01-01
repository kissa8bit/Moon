#ifndef MOON_UTILS_ATTACHMENTS_H
#define MOON_UTILS_ATTACHMENTS_H

#include <vulkan.h>
#include <vector>

#include <utils/imageDescription.h>
#include <utils/imageInfo.h>

#include "vkdefault.h"

namespace moon::utils {

class PhysicalDevice;

// The images of one kind, one for each frame, and how the shaders read them.
class Attachments {
private:
    struct Attachment {
        utils::vkDefault::Image image;
        utils::vkDefault::ImageView imageView;
    };

    std::vector<Attachment> instances;
    utils::vkDefault::Sampler imageSampler;
    utils::ImageInfo imageInfo;
    VkFormat imageFormat{ VK_FORMAT_UNDEFINED };
    VkClearValue imageClearValue{};

public:
    Attachments() = default;
    Attachments(const Attachments& other) = delete;
    Attachments& operator=(const Attachments& other) = delete;
    Attachments(Attachments&& other) noexcept;
    Attachments& operator=(Attachments&& other) noexcept;
    void swap(Attachments& other) noexcept;

    Attachments(
        const PhysicalDevice&               physicalDevice,
        const ImageInfo&                    imageInfo,
        const ImageDescription&             description,
        std::vector<SpareMemory>*           spare = nullptr);   // of each frame, see AttachmentsDatabase::memoryOf

    const VkImage& image(size_t i) const { return instances[i].image; }
    const VkImageView& imageView(size_t i) const { return instances[i].imageView; }
    const MemoryRoom& room(size_t i) const { return instances[i].image.getRoom(); }
    const VkSampler& sampler() const { return imageSampler; }
    const VkFormat& format() const { return imageFormat; }
    const uint32_t& count() const { return imageInfo.count; }
    const utils::ImageInfo& info() const { return imageInfo; }
    const VkClearValue& clearValue() const { return imageClearValue; }
    ShaderResource resource(size_t i) const { return { imageView(i), sampler() }; }
};

} // moon::utils

#endif // MOON_UTILS_ATTACHMENTS_H
