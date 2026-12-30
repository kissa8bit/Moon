#include "descriptorSets.h"

namespace moon::utils {

DescriptorSets::DescriptorSets(VkDevice device, const Bindings& bindings, uint32_t count)
    : descriptorSetLayout(device, bindings), descriptorPool(device, { &descriptorSetLayout }, count),
    descriptorSets(descriptorPool.allocateDescriptorSets(descriptorSetLayout, count))
{}

const vkDefault::DescriptorSetLayout& DescriptorSets::layout() const {
    return descriptorSetLayout;
}

const VkDescriptorSet& DescriptorSets::at(uint32_t index) const {
    return descriptorSets.at(index);
}

void DescriptorSets::write(uint32_t index, const ShaderResources& resources) const {
    descriptorSetLayout.write(at(index), resources);
}

} // moon::utils
