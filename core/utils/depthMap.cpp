#include "depthMap.h"

namespace moon::utils {

DepthMap::DepthMap(const PhysicalDevice& device, const CommandPool& commandPool, const utils::ImageInfo& imageInfo) :
    map(device,
        imageInfo,
        ImageDescription()
            .set(Format::depth)
            .set(ImageUses{ ImageUse::drawn, ImageUse::read, ImageUse::copyTarget })
            .set(Outside::edge))
{
    commandPool.submitOnce([&](const CommandBuffer& commandBuffer) {
        for (uint32_t i = 0; i < map.count(); i++) commandBuffer.clearDepth(map.image(i));
    });
}

const Attachments& DepthMap::attachments() const {
    return map;
}

}
