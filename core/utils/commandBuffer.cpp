#include "commandBuffer.h"

#include "result.h"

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
