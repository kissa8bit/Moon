#include "commandPool.h"

#include "operations.h"
#include "result.h"

namespace moon::utils {

namespace {

std::vector<VkCommandBuffer> allocateCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t count) {
    std::vector<VkCommandBuffer> commandBuffers(count);
    VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = pool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = count;
    Result(vkAllocateCommandBuffers(device, &allocInfo, commandBuffers.data())).check();
    return commandBuffers;
}

}

CommandPool::CommandPool(const Device& device, uint32_t resourceCount)
    : device(device), queue(device(0, 0)), resourceCount(resourceCount), pool(device)
{}

CommandBuffers CommandPool::allocate() const {
    CHECK_M(resourceCount > 0, std::string("[ CommandPool::allocate ] the pool was made without the number of the frames"));
    return CommandBuffers(allocateCommandBuffers(device, pool, resourceCount));
}

void CommandPool::submitOnce(const std::function<void(const CommandBuffer&)>& record) const {
    const CommandBuffer commandBuffer(allocateCommandBuffers(device, pool, 1).front());
    commandBuffer.beginOnce();
    record(commandBuffer);
    commandBuffer.end();

    const VkCommandBuffer& handle = commandBuffer;
    VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &handle;
    Result(vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE)).check();
    Result(vkQueueWaitIdle(queue)).check();
    vkFreeCommandBuffers(device, pool, 1, &handle);
}

}
