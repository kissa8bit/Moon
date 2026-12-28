#ifndef MOON_UTILS_COMMANDBUFFER_H
#define MOON_UTILS_COMMANDBUFFER_H

#include <vulkan.h>
#include <vector>

#include "types.h"

namespace moon::utils {

// What the commands are recorded into, between begin and end. It is in its pool: a copy is the same buffer.
class CommandBuffer {
private:
    VkCommandBuffer commandBuffer{ VK_NULL_HANDLE };

public:
    CommandBuffer() = default;
    explicit CommandBuffer(VkCommandBuffer commandBuffer);

    // Both forget what was recorded before. After begin the commands may be sent many times, after beginOnce only once.
    void begin() const;
    void beginOnce() const;
    void end() const;

    operator const VkCommandBuffer&() const;
};

// The one of a frame. It knows its number, by which everything else of that frame is taken too.
class FrameCommandBuffer : public CommandBuffer {
private:
    ResourceIndex index;

public:
    FrameCommandBuffer(VkCommandBuffer commandBuffer, ResourceIndex resourceIndex);

    ResourceIndex resourceIndex() const;
};

// one for each frame
class CommandBuffers {
private:
    std::vector<FrameCommandBuffer> commandBuffers;

public:
    CommandBuffers() = default;
    explicit CommandBuffers(const std::vector<VkCommandBuffer>& handles);

    const FrameCommandBuffer& operator[](ResourceIndex resourceIndex) const;
    uint32_t count() const;
};

}
#endif // MOON_UTILS_COMMANDBUFFER_H
