#ifndef MOON_UTILS_NODE_H
#define MOON_UTILS_NODE_H

#include <vector>

#include <utils/commandBuffer.h>
#include <utils/queue.h>
#include <utils/semaphore.h>

#include "types.h"

namespace moon::utils {

class Device;

struct PipelineStage{
    struct Frame {
        std::vector<CommandBuffer> commandBuffers;
        Semaphores wait;
        Semaphores signal;
    };
    std::vector<Frame> frames;

    Waiting waiting{ Waiting::all };
    Queue queue;

    PipelineStage(const std::vector<CommandBuffers>& commandBuffers, Waiting waiting, const Queue& queue);
    void submit(ResourceIndex resourceIndex, const Semaphores& waitSemaphores) const;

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
    PipelineNode(const Device& device, PipelineStages&& stages, PipelineNode* next = nullptr);

    // The first node of a chain waits for externalSemaphores, each next one for the previous.
    Semaphores submit(ResourceIndex resourceIndex, const Semaphores& externalSemaphores = {}) const;
};

using PipelineNodes = std::vector<PipelineNode>;

}
#endif // MOON_UTILS_NODE_H
