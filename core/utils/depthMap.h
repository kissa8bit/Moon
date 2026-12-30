#ifndef MOON_UTILS_DEPTHMAP_H
#define MOON_UTILS_DEPTHMAP_H

#include "attachments.h"
#include "commandPool.h"
#include "device.h"
#include "texture.h"

namespace moon::utils {

class DepthMap {
private:
    struct Map {
        utils::Attachments attachments;
        utils::SharedDescriptorPool::Sets descriptorSets;

        Map() = default;
        Map(const PhysicalDevice& device, const utils::vkDefault::ImageInfo& imageInfo);
    } map;

    utils::vkDefault::ImageInfo imageInfo;

public:
    DepthMap() = default;
    DepthMap(const PhysicalDevice& device, const CommandPool& commandPool, const utils::vkDefault::ImageInfo& imageInfo);
    void update();

    const DescriptorSet& getDescriptorSet(const FrameCommandBuffer& commandBuffer) const;
    const utils::Attachments& attachments() const;

    static Bindings bindings();
};

}
#endif // MOON_UTILS_DEPTHMAP_H
