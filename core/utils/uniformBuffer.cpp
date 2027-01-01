#include "uniformBuffer.h"

#include <string>

namespace moon::utils {

UniformBuffer::UniformBuffer(const PhysicalDevice& physicalDevice, uint32_t imageCount, size_t size) : outdated(imageCount, true) {
    for (uint32_t i = 0; i < imageCount; i++) {
        cache.emplace_back(physicalDevice, size, Buffer::copySource, Buffer::Place::host, "UniformBuffer, cache " + std::to_string(i));
        device.emplace_back(physicalDevice, size, Buffer::uniform | Buffer::storage | Buffer::copyTarget, Buffer::Place::device, "UniformBuffer, device " + std::to_string(i));
    }
}

void UniformBuffer::raiseFlags() {
    outdated.assign(outdated.size(), true);
}

void UniformBuffer::update(const FrameCommandBuffer& commandBuffer, const void* data) {
    const auto index = commandBuffer.resourceIndex().get();
    if (index >= device.size() || !outdated[index]) return;

    outdated[index] = false;
    cache[index].copy(data);
    commandBuffer.copy(cache[index], device[index]);
}

} // moon::utils
