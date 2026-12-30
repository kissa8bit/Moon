#ifndef MOON_UTILS_DESCRIPTORSETS_H
#define MOON_UTILS_DESCRIPTORSETS_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

#include "vkdefault.h"

namespace moon::utils {

// Descriptor sets of one layout with a pool of their own: what a stage of the render gives its shaders to read. Mostly there
// is one for each frame. The objects of the scene are many, they take theirs from SharedDescriptorPool.
class DescriptorSets {
private:
    vkDefault::DescriptorSetLayout descriptorSetLayout;
    vkDefault::DescriptorPool descriptorPool;
    vkDefault::DescriptorSets descriptorSets;

public:
    DescriptorSets() = default;
    DescriptorSets(VkDevice device, const Bindings& bindings, uint32_t count);

    // the pipelines are made for it
    const vkDefault::DescriptorSetLayout& layout() const;
    const VkDescriptorSet& at(uint32_t index) const;
    void write(uint32_t index, const ShaderResources& resources) const;
};

} // moon::utils

#endif // MOON_UTILS_DESCRIPTORSETS_H
