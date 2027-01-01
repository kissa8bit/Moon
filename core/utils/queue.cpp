#include "queue.h"

#include "fence.h"
#include "result.h"

namespace moon::utils {

namespace {

VkPipelineStageFlags toVulkan(Waiting waiting) {
    switch (waiting) {
        case Waiting::all: break;
        case Waiting::copies: return VK_PIPELINE_STAGE_TRANSFER_BIT;
        case Waiting::imageReads: return VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
    return VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
}

}

Queue::Queue(VkQueue queue) : queue(queue) {}

void Queue::submit(const Submission& submission, VkFence fence) const {
    const std::vector<VkCommandBuffer> commandBuffers(submission.commandBuffers.begin(), submission.commandBuffers.end());
    const std::vector<VkSemaphore> wait(submission.wait.begin(), submission.wait.end());
    const std::vector<VkSemaphore> signal(submission.signal.begin(), submission.signal.end());
    const std::vector<VkPipelineStageFlags> waitStages(wait.size(), toVulkan(submission.waiting));

    VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = static_cast<uint32_t>(wait.size());
        submitInfo.pWaitSemaphores = wait.data();
        submitInfo.pWaitDstStageMask = waitStages.data();
        submitInfo.commandBufferCount = static_cast<uint32_t>(commandBuffers.size());
        submitInfo.pCommandBuffers = commandBuffers.data();
        submitInfo.signalSemaphoreCount = static_cast<uint32_t>(signal.size());
        submitInfo.pSignalSemaphores = signal.data();
    Result(vkQueueSubmit(queue, 1, &submitInfo, fence)).check();
}

void Queue::submit(const Submission& submission) const {
    submit(submission, VkFence(VK_NULL_HANDLE));
}

void Queue::submit(const Submission& submission, const Fence& fence) const {
    submit(submission, static_cast<const VkFence&>(fence));
}

void Queue::waitIdle() const {
    Result(vkQueueWaitIdle(queue)).check();
}

Queue::operator VkQueue() const {
    return queue;
}

}
