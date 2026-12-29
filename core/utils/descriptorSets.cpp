#include "descriptorSets.h"

namespace moon::utils {

DescriptorSets::DescriptorSets(VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t count)
    : descriptorSetLayout(device, bindings), descriptorPool(device, { &descriptorSetLayout }, count),
    descriptorSets(descriptorPool.allocateDescriptorSets(descriptorSetLayout, count))
{}

const vkDefault::DescriptorSetLayout& DescriptorSets::layout() const {
    return descriptorSetLayout;
}

const VkDescriptorSet& DescriptorSets::at(uint32_t index) const {
    return descriptorSets.at(index);
}

} // moon::utils
