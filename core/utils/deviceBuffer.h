#ifndef MOON_UTILS_DEVICEBUFFER_H
#define MOON_UTILS_DEVICEBUFFER_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <utils/buffer.h>
#include <utils/commandBuffer.h>

namespace moon::utils {

// A buffer of the device with the data in it, once the commands are done; the cache is what they copy from.
Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const void* data, size_t size, uint32_t usage, Buffer& cache);

template<typename T>
Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const std::vector<T>& data, uint32_t usage, Buffer& cache) {
    return createDeviceBuffer(device, commandBuffer, data.data(), data.size() * sizeof(T), usage, cache);
}

} // moon::utils

#endif // MOON_UTILS_DEVICEBUFFER_H
