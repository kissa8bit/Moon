#ifndef MOON_UTILS_COMMANDPOOL_H
#define MOON_UTILS_COMMANDPOOL_H

#include <vulkan.h>
#include <functional>

#include "commandBuffer.h"
#include "device.h"
#include "vkdefault.h"

namespace moon::utils {

// Gives the command buffers and keeps them: they live as long as the pool.
class CommandPool {
private:
    VkDevice device{ VK_NULL_HANDLE };
    VkQueue queue{ VK_NULL_HANDLE };
    uint32_t resourceCount{ 0 };
    vkDefault::CommandPool pool;

public:
    CommandPool() = default;
    // without the number of the frames it is only for submitOnce
    explicit CommandPool(const Device& device, uint32_t resourceCount = 0);

    // one for each frame, new ones every time
    CommandBuffers allocate() const;

    // For what is done out of the frames, such as loading: records, sends to the queue and waits till all of it is done.
    void submitOnce(const std::function<void(const CommandBuffer&)>& record) const;
};

}
#endif // MOON_UTILS_COMMANDPOOL_H
