#ifndef MOON_UTILS_COMMANDBUFFER_H
#define MOON_UTILS_COMMANDBUFFER_H

#include <vulkan.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "types.h"

namespace moon::utils {

class Buffer;

enum class IndexType {
    uint16,
    uint32
};

// what CommandBuffer::drawIndirect reads from the buffer
struct DrawArguments {
    uint32_t vertexCount{ 0 };
    uint32_t instanceCount{ 0 };
    uint32_t firstVertex{ 0 };
    uint32_t firstInstance{ 0 };
};

// What an image is ready for. The commands turn it from one to another, a render pass leaves its images ready to be read.
enum class ImageState {
    unknown,        // what was in it is dropped
    read,           // by the shaders
    written,        // by the compute shaders, they may read it as well
    copySource,
    copyTarget,
    shown           // in the window
};

struct ImageTransition {
    VkImage image{ VK_NULL_HANDLE };
    ImageState from{ ImageState::unknown };
    ImageState to{ ImageState::read };
    bool isDepth{ false };
};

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

    void bindVertexBuffer(const Buffer& vertices) const;
    void bindIndexBuffer(const Buffer& indices, IndexType type) const;

    // By the pipeline bound, see Pipeline::bind.
    void draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0) const;
    void drawIndexed(uint32_t indexCount, uint32_t firstIndex = 0) const;
    // offset - of the DrawArguments, in bytes
    void drawIndirect(const Buffer& arguments, size_t offset) const;

    // By the compute pipeline bound, the numbers of its groups.
    void dispatch(uint32_t x, uint32_t y = 1) const;

    // the whole of it, to the beginning of the other
    void copy(const Buffer& from, const Buffer& to) const;
    // The shaders after it see what was copied to the buffers before.
    void waitForCopies() const;
    // The compute shaders after it see what those before have written.
    void waitForCompute() const;
    // All of the images wait for what was done with any of them before.
    void transition(const std::vector<ImageTransition>& transitions) const;
    // Makes transparent black an image that is ready to be read, and it is again.
    void clear(VkImage image) const;
    // Makes the farthest everywhere a depth, whatever was in it, and it is ready to be read.
    void clearDepth(VkImage image) const;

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
