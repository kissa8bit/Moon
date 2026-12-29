#include "recordedCommands.h"

namespace moon::utils {

RecordedCommands::RecordedCommands(const CommandPool& commandPool)
    : buffers(commandPool.allocate()), outdated(buffers.count(), true)
{}

void RecordedCommands::requestUpdate() {
    outdated.assign(buffers.count(), true);
}

void RecordedCommands::update(ResourceIndex resourceIndex, const std::function<void(const FrameCommandBuffer&)>& record) {
    if (!outdated.at(resourceIndex.get())) return;
    outdated.at(resourceIndex.get()) = false;

    const auto& commandBuffer = buffers[resourceIndex];
    commandBuffer.begin();
    record(commandBuffer);
    commandBuffer.end();
}

const CommandBuffers& RecordedCommands::commandBuffers() const {
    return buffers;
}

} // moon::utils
