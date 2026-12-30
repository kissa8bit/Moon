#include "camera.h"

#include <utils/operations.h>

namespace moon::interfaces {

const VkDescriptorSet& Camera::getDescriptorSet(utils::ResourceIndex resourceIndex) const {
    return descriptorSets.at(resourceIndex.get());
}

utils::Bindings Camera::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment } };
}

} // moon::interfaces
