#ifndef MOON_UTILS_NODE_H
#define MOON_UTILS_NODE_H

#include <vector>

#include <vulkan.h>

#include "vkdefault.h"
#include "semaphore.h"
#include "types.h"

namespace moon::utils {

struct PipelineStage{
    struct Frame {
        std::vector<VkCommandBuffer> commandBuffers;
        Semaphores wait;
        Semaphores signal;
    };
    std::vector<Frame> frames;

    VkPipelineStageFlags waitStagesMask{};
    VkQueue queue{VK_NULL_HANDLE};

    PipelineStage(const std::vector<const vkDefault::CommandBuffers*>& commandBuffers, VkPipelineStageFlags waitStagesMask, VkQueue queue);
    VkResult submit(ResourceIndex resourceIndex, const Semaphores& waitSemaphores) const;

	bool empty() const;
};

using PipelineStages = std::vector<PipelineStage>;

class PipelineNode{
private:
    PipelineStages stages;
    PipelineNode* next{nullptr};

    Semaphores semaphores(ResourceIndex resourceIndex) const;

public:
    PipelineNode() = default;
    PipelineNode(VkDevice device, PipelineStages&& stages, PipelineNode* next = nullptr);

    // The first node of a chain waits for externalSemaphores, each next one for the previous.
    Semaphores submit(ResourceIndex resourceIndex, const Semaphores& externalSemaphores = {}) const;
};

using PipelineNodes = std::vector<PipelineNode>;

}
#endif // MOON_UTILS_NODE_H
