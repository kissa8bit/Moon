#ifndef MOON_UTILS_FENCE_H
#define MOON_UTILS_FENCE_H

#include <vulkan.h>
#include <vector>

#include "vkdefault.h"

namespace moon::utils {

class Device;

// The CPU waits here for the work it has sent to the GPU. A new one is not waited for: there is no work yet.
class Fence {
private:
    VkDevice device{ VK_NULL_HANDLE };
    vkDefault::Fence fence;

public:
    explicit Fence(const Device& device);

    void wait() const;
    // Before new work is sent with it, and only if it will be sent: the next wait would never end otherwise.
    void reset() const;

    operator const VkFence&() const;
};

using Fences = std::vector<Fence>;

}
#endif // MOON_UTILS_FENCE_H
