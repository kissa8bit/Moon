#ifndef MOON_UTILS_ATTACHMENTSDATABASE_H
#define MOON_UTILS_ATTACHMENTSDATABASE_H

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include <utils/attachments.h>
#include <utils/texture.h>

#include "types.h"

namespace moon::utils {

// The images of the passes by their names, and what is read instead of those which are not there.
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
    ShaderResource resource(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId = std::nullopt) const;
    ShaderResource emptyResource(const utils::ImageName& id = utils::ImageName("")) const;
};

} // moon::utils

#endif // MOON_UTILS_ATTACHMENTSDATABASE_H
