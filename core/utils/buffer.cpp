#include "buffer.h"

#include "memory.h"
#include "operations.h"

#include <cstring>

namespace moon::utils {

Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const void* data, size_t size, uint32_t usage, Buffer& cache) {
    cache = Buffer(device, size, Buffer::copySource, Buffer::Place::host);
    Buffer deviceLocal(device, size, usage | Buffer::copyTarget, Buffer::Place::device);

    Memory::instance().nameMemory(cache, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", createBuffer, staging");
    Memory::instance().nameMemory(deviceLocal, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", createBuffer, deviceLocal");

    cache.copy(data);

    buffer::copy(commandBuffer, size, cache, deviceLocal);
    return deviceLocal;
}

UniformBuffer::UniformBuffer(const PhysicalDevice& physicalDevice, uint32_t imageCount, size_t size)
    : cache(imageCount), device(imageCount), size(size)
{
    for (uint32_t i = 0; i < imageCount; i++) {
        cache[i] = Buffer(physicalDevice, size, Buffer::uniform | Buffer::copySource, Buffer::Place::host);
        device[i] = Buffer(physicalDevice, size, Buffer::uniform | Buffer::copyTarget, Buffer::Place::device);
        Memory::instance().nameMemory(cache[i], std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", UniformBuffer::UniformBuffer, cache " + std::to_string(i));
        Memory::instance().nameMemory(device[i], std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", UniformBuffer::UniformBuffer, device " + std::to_string(i));
    }
}

void UniformBuffer::raiseFlags() {
    for (auto& buffer : device) buffer.raiseFlag();
}

void UniformBuffer::update(const FrameCommandBuffer& commandBuffer, const void* data) {
    const auto index = commandBuffer.resourceIndex().get();
    if (index >= device.size()) return;
    if (device[index].dropFlag()) {
        cache[index].copy(data);
        buffer::copy(commandBuffer, size, cache[index], device[index]);
    }
}

}
