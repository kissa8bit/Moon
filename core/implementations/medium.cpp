#include "medium.h"

#include <utils/operations.h>

namespace moon::implementations {

void Medium::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

void Medium::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniform.create(device, utils::DescriptorPoolType::Mediums, interfaces::Medium::bindings(), imageCount);
}

Medium::Buffer& Medium::change() {
    return uniform.change();
}

const Medium::Buffer& Medium::buffer() const {
    return uniform.data();
}

} // moon::implementations
