#include "medium.h"

namespace moon::interfaces {

const VkDescriptorSet& Medium::getDescriptorSet(utils::ResourceIndex resourceIndex) const {
    return descriptorSets.at(resourceIndex.get());
}

utils::vkDefault::DescriptorSetLayout Medium::createDescriptorSetLayout(VkDevice device) {
    return utils::vkDefault::DescriptorSetLayout(device, { utils::vkDefault::bufferFragmentLayoutBinding(0, 1) });
}

} // moon::interfaces
