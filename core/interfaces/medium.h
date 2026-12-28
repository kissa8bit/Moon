#ifndef MOON_INTERFACES_MEDIUM_H
#define MOON_INTERFACES_MEDIUM_H

#include <vulkan.h>

#include <utils/commandBuffer.h>
#include <utils/vkdefault.h>
#include <utils/device.h>
#include <utils/types.h>

namespace moon::interfaces {

// What the space between the objects is filled with, one for the scene.
class Medium {
protected:
    utils::SharedDescriptorPool::Sets descriptorSets;

public:
    virtual ~Medium(){};

    const VkDescriptorSet& getDescriptorSet(utils::ResourceIndex resourceIndex) const;
    virtual void create(const utils::PhysicalDevice& device, uint32_t imageCount) = 0;
    virtual void update(const utils::FrameCommandBuffer& commandBuffer) = 0;

    static utils::vkDefault::DescriptorSetLayout createDescriptorSetLayout(VkDevice device);
};

} // moon::interfaces

#endif // MOON_INTERFACES_MEDIUM_H
