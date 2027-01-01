#ifndef MOON_UTILS_UNIFORMBUFFER_H
#define MOON_UTILS_UNIFORMBUFFER_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <utils/buffer.h>
#include <utils/commandBuffer.h>

namespace moon::utils {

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

} // moon::utils

#endif // MOON_UTILS_UNIFORMBUFFER_H
