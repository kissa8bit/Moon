#include "medium.h"

namespace moon::interfaces {

const VkDescriptorSet& Medium::getDescriptorSet(utils::ResourceIndex resourceIndex) const {
    return descriptorSets.at(resourceIndex.get());
}

utils::Bindings Medium::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::fragment } };
}

} // moon::interfaces
