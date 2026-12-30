#include "medium.h"

namespace moon::implementations {

void Medium::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniform.create(device, utils::DescriptorPoolType::Mediums, interfaces::Medium::bindings(), imageCount);
}

} // moon::implementations
