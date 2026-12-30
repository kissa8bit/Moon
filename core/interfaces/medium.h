#ifndef MOON_INTERFACES_MEDIUM_H
#define MOON_INTERFACES_MEDIUM_H

#include <utils/commandBuffer.h>
#include <utils/vkdefault.h>
#include <utils/device.h>
#include <utils/types.h>

namespace moon::interfaces {

// What the space between the objects is filled with, one for the scene.
class Medium {
public:
    virtual ~Medium(){};

    virtual const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const = 0;
    virtual void create(const utils::PhysicalDevice& device, uint32_t imageCount) = 0;
    virtual void update(const utils::FrameCommandBuffer& commandBuffer) = 0;

    static utils::Bindings bindings();
};

} // moon::interfaces

#endif // MOON_INTERFACES_MEDIUM_H
