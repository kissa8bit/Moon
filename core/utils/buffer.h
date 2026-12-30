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

void createDeviceBuffer(VkPhysicalDevice physicalDevice, VkDevice device, VkCommandBuffer commandBuffer, size_t bufferSize, const void* data, VkBufferUsageFlagBits usage, Buffer& cache, Buffer& deviceLocal);

// Data the host changes and the shaders read, a buffer for each frame: a frame takes them anew only when they have changed.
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
