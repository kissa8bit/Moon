#include "pipelineNode.h"
#include "operations.h"

namespace moon::utils {

PipelineStage::PipelineStage(const std::vector<CommandBuffers>& commandBuffers, VkPipelineStageFlags waitStagesMask, const Queue& queue)
    : waitStagesMask(waitStagesMask), queue(queue)
{
    if (commandBuffers.empty()) return;

    const uint32_t frameCount = commandBuffers.front().count();
    for (uint32_t i = 0; i < frameCount; ++i) {
        auto& frame = frames.emplace_back();
        for (const auto& buffers : commandBuffers) {
            frame.commandBuffers.push_back(buffers[ResourceIndex(i)]);
        }
    }
}

bool PipelineStage::empty() const {
    return frames.empty();
}

void PipelineStage::submit(ResourceIndex resourceIndex, const Semaphores& waitSemaphores) const {
    const auto& frame = frames.at(resourceIndex.get());
    queue.submit({ .commandBuffers = frame.commandBuffers, .wait = waitSemaphores, .waitStages = waitStagesMask, .signal = frame.signal });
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
        stage.submit(resourceIndex, externalSemaphores.empty() ? previous : externalSemaphores);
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
