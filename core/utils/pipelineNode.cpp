#include "pipelineNode.h"
#include "operations.h"

#include <unordered_set>

namespace moon::utils {

PipelineStage::PipelineStage(const std::vector<const vkDefault::CommandBuffers*>& commandBuffers, VkPipelineStageFlags waitStagesMask, VkQueue queue)
    : waitStagesMask(waitStagesMask), queue(queue)
{
    if (commandBuffers.size() == 0) return;

    std::unordered_set<size_t> sizes;
    for (const auto& fcb : commandBuffers) {
        sizes.insert(fcb->size());
    }

    if (!CHECK_M(sizes.size() == 1, std::string("[PipelineStage::PipelineStage] input commandBuffers must be same size"))) return;

    const size_t frameCount = *sizes.begin();
    frames.resize(frameCount);

    for (size_t idx = 0; idx < frameCount; ++idx) {
        for (const auto& fcb : commandBuffers) {
            frames[idx].commandBuffers.push_back((*fcb)[idx]);
        }
    }
}

bool PipelineStage::empty() const {
    return frames.empty();
}

VkResult PipelineStage::submit(ResourceIndex resourceIndex, const Semaphores& waitSemaphores) const {
    const auto& frame = frames.at(resourceIndex.get());

    const auto wait = handles(waitSemaphores);
    const auto signal = handles(frame.signal);
    const std::vector<VkPipelineStageFlags> waitStages(wait.size(), waitStagesMask);

    VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = static_cast<uint32_t>(wait.size());
        submitInfo.pWaitSemaphores = wait.data();
        submitInfo.pWaitDstStageMask = waitStages.data();
        submitInfo.commandBufferCount = static_cast<uint32_t>(frame.commandBuffers.size());
        submitInfo.pCommandBuffers = frame.commandBuffers.data();
        submitInfo.signalSemaphoreCount = static_cast<uint32_t>(signal.size());
        submitInfo.pSignalSemaphores = signal.data();
    return vkQueueSubmit(queue, 1, &submitInfo, VK_NULL_HANDLE);
}

PipelineNode::PipelineNode(VkDevice device, PipelineStages&& instages, PipelineNode* next) : stages(std::move(instages)), next(next) {
    for (auto& currentStage : stages) {
        for (size_t frameIndex = 0; frameIndex < currentStage.frames.size(); ++frameIndex) {
            auto& frame = currentStage.frames[frameIndex];
            if (next) {
                for (auto& nextStage : next->stages) {
                    const auto& signal = frame.signal.emplace_back(device);
                    nextStage.frames.at(frameIndex).wait.push_back(signal);
                }
            } else {
                frame.signal.emplace_back(device);
            }
        }
    }
}

Semaphores PipelineNode::submit(ResourceIndex resourceIndex, const Semaphores& externalSemaphores) const {
    CHECK_M(externalSemaphores.empty() || stages.size() == 1, std::string("[PipelineStage::submit] first PipelineNode must have single PipelineStage"));

    for(const auto& stage: stages){
        const auto& previous = stage.frames.at(resourceIndex.get()).wait;
        CHECK(stage.submit(resourceIndex, externalSemaphores.empty() ? previous : externalSemaphores));
    }

    return next ? next->submit(resourceIndex) : semaphores(resourceIndex);
}

Semaphores PipelineNode::semaphores(ResourceIndex resourceIndex) const {
    Semaphores semaphores;
    for (const auto& stage : stages) {
        const auto& signal = stage.frames.at(resourceIndex.get()).signal;
        CHECK_M(signal.size() == 1, std::string("[PipelineStage::semaphores] each final PipelineStage must have single signal semaphore"));
        semaphores.push_back(signal.front());
    }
    return semaphores;
}

}
