#ifndef MOON_UTILS_RECORDEDCOMMANDS_H
#define MOON_UTILS_RECORDEDCOMMANDS_H

#include <functional>
#include <vector>

#include <utils/commandBuffer.h>
#include <utils/commandPool.h>

#include "types.h"

namespace moon::utils {

// The commands which are recorded once and sent every frame, till they are asked to be recorded again. There is a command
// buffer for each frame, and it is recorded only when the turn of its frame comes: before that the GPU may still read it.
class RecordedCommands {
private:
    CommandBuffers buffers;
    std::vector<bool> outdated;     // by the number of the frame

public:
    RecordedCommands() = default;
    // nothing is recorded yet, the first update of each frame does it
    explicit RecordedCommands(const CommandPool& commandPool);

    // for all the frames
    void requestUpdate();
    // records the ones of the frame if it was asked for
    void update(ResourceIndex resourceIndex, const std::function<void(const FrameCommandBuffer&)>& record);

    // what is sent to the queue
    const CommandBuffers& commandBuffers() const;
};

} // moon::utils

#endif // MOON_UTILS_RECORDEDCOMMANDS_H
