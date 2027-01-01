#include "deviceBuffer.h"

namespace moon::utils {

Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const void* data, size_t size, uint32_t usage, Buffer& cache) {
    cache = Buffer(device, size, Buffer::copySource, Buffer::Place::host, "createDeviceBuffer, cache");
    cache.copy(data);

    Buffer buffer(device, size, usage | Buffer::copyTarget, Buffer::Place::device, "createDeviceBuffer, device");
    commandBuffer.copy(cache, buffer);
    return buffer;
}

} // moon::utils
