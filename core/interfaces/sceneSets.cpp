#include "sceneSets.h"

namespace moon::interfaces {

SceneSets::SceneSets(const utils::Device& device, uint32_t imageCount)
    : descriptorSets(device, bindings(), imageCount), outdated(imageCount, true)
{}

void SceneSets::requestUpdate() {
    outdated.assign(outdated.size(), true);
}

void SceneSets::update(utils::ResourceIndex resourceIndex, const Camera& camera, const Medium& medium) {
    const uint32_t frame = resourceIndex.get();
    if (!outdated.at(frame)) return;
    outdated.at(frame) = false;

    descriptorSets.write(frame, { camera.resource(frame), medium.resource(frame) });
}

const utils::DescriptorSet& SceneSets::at(const utils::FrameCommandBuffer& commandBuffer) const {
    return descriptorSets.at(commandBuffer);
}

utils::Bindings SceneSets::bindings() {
    return {
        { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment },
        { utils::Binding::uniformBuffer, utils::Binding::fragment },
    };
}

} // moon::interfaces
