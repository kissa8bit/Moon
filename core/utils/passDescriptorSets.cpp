#include "passDescriptorSets.h"

#include "device.h"

namespace moon::utils {

PassDescriptorSets::PassDescriptorSets(const Device& device, const Bindings& bindings, uint32_t count)
    : descriptorSetLayout(device, bindings), descriptorPool(device, { &descriptorSetLayout }, count),
    descriptorSets(descriptorPool.allocateDescriptorSets(descriptorSetLayout, count))
{}

const vkDefault::DescriptorSetLayout& PassDescriptorSets::layout() const {
    return descriptorSetLayout;
}

const DescriptorSet& PassDescriptorSets::at(const FrameCommandBuffer& commandBuffer) const {
    return at(commandBuffer.resourceIndex().get());
}

const DescriptorSet& PassDescriptorSets::at(uint32_t index) const {
    return descriptorSets.at(index);
}

void PassDescriptorSets::write(uint32_t index, const ShaderResources& resources) const {
    descriptorSetLayout.write(at(index), resources);
}

} // moon::utils
