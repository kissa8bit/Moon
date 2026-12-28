#include "workflow.h"

namespace moon::workflows {

Workflow& Workflow::setDeviceProp(VkPhysicalDevice physical, VkDevice logical){
    physicalDevice = physical;
    device = logical;
    return *this;
}

void Workflow::update(utils::ResourceIndex resourceIndex) {
    if (!created || !outdated.at(resourceIndex.get())) return;
    outdated.at(resourceIndex.get()) = false;

    const auto& commandBuffer = commandBuffers[resourceIndex];
    commandBuffer.begin();
    updateCommandBuffer(commandBuffer);
    commandBuffer.end();
}

void Workflow::requestUpdate() {
    outdated.assign(commandBuffers.count(), true);
}

const utils::CommandBuffers& Workflow::commands() const {
    return commandBuffers;
}

} // moon::workflows
