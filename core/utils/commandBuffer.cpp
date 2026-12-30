#include "commandBuffer.h"

#include "result.h"
#include "vkdefault.h"

namespace moon::utils {

namespace {

void beginCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferUsageFlags flags) {
    VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = flags;
    Result(vkBeginCommandBuffer(commandBuffer, &beginInfo)).check();
}

}

CommandBuffer::CommandBuffer(VkCommandBuffer commandBuffer) : commandBuffer(commandBuffer) {}

void CommandBuffer::begin() const {
    beginCommandBuffer(commandBuffer, 0);
}

void CommandBuffer::beginOnce() const {
    beginCommandBuffer(commandBuffer, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
}

void CommandBuffer::end() const {
    Result(vkEndCommandBuffer(commandBuffer)).check();
}

void CommandBuffer::bindVertexBuffer(const vkDefault::Buffer& vertices) const {
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, vertices, &offset);
}

void CommandBuffer::bindIndexBuffer(const vkDefault::Buffer& indices, IndexType type) const {
    vkCmdBindIndexBuffer(commandBuffer, indices, 0, type == IndexType::uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

void CommandBuffer::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex) const {
    vkCmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, 0);
}

void CommandBuffer::drawIndexed(uint32_t indexCount, uint32_t firstIndex) const {
    vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, 0, 0);
}

void CommandBuffer::drawIndirect(const vkDefault::Buffer& arguments, size_t offset) const {
    static_assert(sizeof(DrawArguments) == sizeof(VkDrawIndirectCommand));
    vkCmdDrawIndirect(commandBuffer, arguments, offset, 1, sizeof(DrawArguments));
}

CommandBuffer::operator const VkCommandBuffer&() const {
    return commandBuffer;
}

FrameCommandBuffer::FrameCommandBuffer(VkCommandBuffer commandBuffer, ResourceIndex resourceIndex)
    : CommandBuffer(commandBuffer), index(resourceIndex)
{}

ResourceIndex FrameCommandBuffer::resourceIndex() const {
    return index;
}

CommandBuffers::CommandBuffers(const std::vector<VkCommandBuffer>& handles) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(handles.size()); i++) {
        commandBuffers.emplace_back(handles[i], ResourceIndex(i));
    }
}

const FrameCommandBuffer& CommandBuffers::operator[](ResourceIndex resourceIndex) const {
    return commandBuffers.at(resourceIndex.get());
}

uint32_t CommandBuffers::count() const {
    return static_cast<uint32_t>(commandBuffers.size());
}

}
