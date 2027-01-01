#include "attachmentsDatabase.h"

#include "check.h"

#include <algorithm>

namespace moon::utils {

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

ShaderResource AttachmentsDatabase::resource(const utils::AttachmentName& id, const uint32_t imageIndex, const std::optional<utils::ImageName>& emptyTextureId) const {
    const auto attachment = get(id);
    return attachment ? attachment->resource(imageIndex) : emptyResource(emptyTextureId.value_or(utils::ImageName()));
}

ShaderResource AttachmentsDatabase::emptyResource(const utils::ImageName& id) const {
    const Texture* empty = getEmpty(id);
    return empty ? ShaderResource(*empty) : ShaderResource();
}

} // moon::utils
