#ifndef MOON_UTILS_BUFFER_H
#define MOON_UTILS_BUFFER_H

#include <vulkan.h>
#include <cstddef>
#include <string>
#include <vector>

#include "commandBuffer.h"
#include "device.h"

namespace moon::utils {

class Buffer {
public:
    // what it is for, a sum of these
    enum Usage : uint32_t {
        vertices = 1,
        indices = 2,
        uniform = 4,
        storage = 8,
        indirect = 16,      // the arguments of a drawing, see CommandBuffer::drawIndirect
        copySource = 32,
        copyTarget = 64
    };
    enum class Place {
        host,       // the host writes it, the shaders read it from there
        device,     // the device alone sees it, it is filled by copying
        shared      // of the device and seen by the host: a phone has no other, a desktop has enough of it
    };

private:
    VkDevice device{ VK_NULL_HANDLE };
    VkBuffer descriptor{ VK_NULL_HANDLE };
    VkDeviceMemory memory{ VK_NULL_HANDLE };
    VkDeviceSize memoryOffset{ 0 };
    bool sliced{ false };       // the memory is a slot of a block for many buffers, see Memory::allocateSlice
    void* mapped{ nullptr };    // none if the host does not see it
    size_t bytes{ 0 };

    void swap(Buffer& other) noexcept;

public:
    ~Buffer();
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    // the name is for the list of what takes the memory
    Buffer(const PhysicalDevice& device, size_t size, uint32_t usage, Place place, const std::string& name = "");

    // Only if the host sees it: the data into it, into the whole of it or from offset on, and out of the whole of it.
    void copy(const void* data);
    void copy(const void* data, size_t offset, size_t size);
    void read(void* data) const;

    size_t size() const;

    operator const VkBuffer&() const;
};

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
    std::vector<bool> outdated;

public:
    UniformBuffer() = default;
    UniformBuffer(const PhysicalDevice& device, uint32_t imageCount, size_t size);

    void raiseFlags();      // the data have changed
    void update(const FrameCommandBuffer& commandBuffer, const void* data);

    const Buffers& buffers() const { return device; }   // of the frames, for the shaders
};

}
#endif // MOON_UTILS_BUFFER_H
