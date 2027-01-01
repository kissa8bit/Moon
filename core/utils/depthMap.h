#ifndef MOON_UTILS_DEPTHMAP_H
#define MOON_UTILS_DEPTHMAP_H

#include <utils/attachments.h>
#include <utils/commandPool.h>
#include <utils/device.h>

namespace moon::utils {

// What a light sees, an image for each frame; nothing casts a shadow till it is drawn.
class DepthMap {
private:
    utils::Attachments map;

public:
    DepthMap() = default;
    DepthMap(const PhysicalDevice& device, const CommandPool& commandPool, const utils::ImageInfo& imageInfo);

    const utils::Attachments& attachments() const;
};

}
#endif // MOON_UTILS_DEPTHMAP_H
