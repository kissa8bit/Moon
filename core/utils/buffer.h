#ifndef MOON_UTILS_BUFFER_H
#define MOON_UTILS_BUFFER_H

#include <vulkan.h>
#include <vector>

#include "commandBuffer.h"
#include "types.h"
#include "vkdefault.h"
#include "device.h"

namespace moon::utils {

using Buffer = vkDefault::Buffer;
using Buffers = std::vector<Buffer>;

// A buffer of the device with the data in it, once the commands are done; the cache is what they copy from.
Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const void* data, size_t size, uint32_t usage, Buffer& cache);

template<typename T>
Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const std::vector<T>& data, uint32_t usage, Buffer& cache) {
    return createDeviceBuffer(device, commandBuffer, data.data(), data.size() * sizeof(T), usage, cache);
}

// Data the host changes and the shaders read, a buffer for each frame: a frame takes them anew only when they have changed.
// The shaders may have it as a storage buffer too, when they do not know how much there is.
class UniformBuffer {
private:
    Buffers cache;
    Buffers device;
    size_t size{ 0 };

public:
    UniformBuffer() = default;
    UniformBuffer(const PhysicalDevice& device, uint32_t imageCount, size_t size);

    void raiseFlags();      // the data have changed
    void update(const FrameCommandBuffer& commandBuffer, const void* data);

    const Buffers& buffers() const { return device; }   // of the frames, for the shaders
};

}
#endif // MOON_UTILS_BUFFER_H
