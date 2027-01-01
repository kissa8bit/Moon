#ifndef MOON_UTILS_ATTACHMENTS_H
#define MOON_UTILS_ATTACHMENTS_H

#include <vulkan.h>
#include <vector>
#include <unordered_map>
#include <string>
#include <optional>

#include "imageDescription.h"
#include "types.h"
#include "vkdefault.h"
#include "texture.h"

namespace moon::utils {

// The images of one kind, one for each frame, and how the shaders read them.
class Attachments {
private:
    struct Attachment {
        utils::vkDefault::Image image;
        utils::vkDefault::ImageView imageView;
    };

    std::vector<Attachment> instances;
    utils::vkDefault::Sampler imageSampler;
    utils::vkDefault::ImageInfo imageInfo;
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
        VkPhysicalDevice                    physicalDevice,
        VkDevice                            device,
        const utils::vkDefault::ImageInfo&  imageInfo,
        const ImageDescription&             description,
        std::vector<SpareMemory>*           spare = nullptr);   // of each frame, see AttachmentsDatabase::memoryOf

    const VkImage& image(size_t i) const { return instances[i].image; }
    const VkImageView& imageView(size_t i) const { return instances[i].imageView; }
    const MemoryRoom& room(size_t i) const { return instances[i].image.getRoom(); }
    const VkSampler& sampler() const { return imageSampler; }
    const VkFormat& format() const { return imageFormat; }
    const uint32_t& count() const { return imageInfo.Count; }
    const utils::vkDefault::ImageInfo& info() const { return imageInfo; }
    const VkClearValue& clearValue() const { return imageClearValue; }
    ShaderResource resource(size_t i) const { return { imageView(i), sampler() }; }
};

struct AttachmentsDatabase {
    utils::ImageName defaultEmptyTexture;
    std::unordered_map<utils::ImageName, const Texture*> emptyTexturesMap;
    std::unordered_map<utils::AttachmentName, const Attachments*> attachmentsMap;

    AttachmentsDatabase() = default;
    AttachmentsDatabase(const utils::ImageName& emptyTextureId, Texture* emptyTexture);
    AttachmentsDatabase(const AttachmentsDatabase&) = default;
    AttachmentsDatabase& operator=(const AttachmentsDatabase&) = default;

    void destroy();

    bool addEmptyTexture(const utils::ImageName& id, Texture* emptyTexture);
    bool addAttachmentData(const utils::AttachmentName& id, const Attachments* pImages);
    const Attachments* get(const utils::AttachmentName& id) const;
    // For the images that are drawn after the last reading of these ones, of each frame.
    std::vector<SpareMemory> memoryOf(const std::vector<utils::AttachmentName>& ids) const;
    const Texture* getEmpty(const utils::ImageName& id = utils::ImageName("")) const;
    VkImageView imageView(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId = std::nullopt) const;
    VkSampler sampler(const utils::AttachmentName& id, const std::optional<utils::ImageName>& emptyTextureId = std::nullopt) const;
    ShaderResource resource(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId = std::nullopt) const;
    ShaderResource emptyResource(const utils::ImageName& id = utils::ImageName("")) const;
};

} // moon::utils

#endif // MOON_UTILS_ATTACHMENTS_H
