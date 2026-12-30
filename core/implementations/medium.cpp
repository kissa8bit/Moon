#include "medium.h"

#include <utils/operations.h>

namespace moon::implementations {

Medium::Medium()
    : uniformBuffer(&hostBuffer, sizeof(hostBuffer))
{}

void Medium::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniformBuffer.update(commandBuffer);
}

void Medium::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);
    createDescriptors(device, imageCount);
}

void Medium::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptorSets = device.device().descriptorPool(utils::DescriptorPoolType::Mediums).allocate(interfaces::Medium::bindings(), imageCount);

    for (size_t i = 0; i < imageCount; i++) {
        descriptorSets.write(i, { uniformBuffer.device.at(i) });
    }
}

Medium::Buffer& Medium::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

const Medium::Buffer& Medium::buffer() const {
    return hostBuffer;
}

} // moon::implementations
