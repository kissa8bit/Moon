#ifndef MOON_UTILS_PASSDESCRIPTORSETS_H
#define MOON_UTILS_PASSDESCRIPTORSETS_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

#include "commandBuffer.h"
#include "vkdefault.h"

namespace moon::utils {

class Device;

// Descriptor sets of one layout with a pool of their own: what a stage of the render gives its shaders to read. Mostly there
// is one for each frame. The objects of the scene are many, they take theirs from SharedDescriptorPool.
class PassDescriptorSets {
private:
    vkDefault::DescriptorSetLayout descriptorSetLayout;
    vkDefault::DescriptorPool descriptorPool;
    DescriptorSets descriptorSets;

public:
    PassDescriptorSets() = default;
    PassDescriptorSets(const Device& device, const Bindings& bindings, uint32_t count);

    // the pipelines are made for it
    const vkDefault::DescriptorSetLayout& layout() const;
    // of the frame, if there is one for each
    const DescriptorSet& at(const FrameCommandBuffer& commandBuffer) const;
    const DescriptorSet& at(uint32_t index) const;
    void write(uint32_t index, const ShaderResources& resources) const;
};

} // moon::utils

#endif // MOON_UTILS_PASSDESCRIPTORSETS_H
