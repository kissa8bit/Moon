#ifndef MOON_UTILS_SEMAPHORE_H
#define MOON_UTILS_SEMAPHORE_H

#include <vulkan.h>
#include <memory>
#include <vector>

#include "vkdefault.h"

namespace moon::utils {

// The GPU waits here with one work for another, the CPU does not (see Fence). A copy is the same semaphore: one work is
// sent to signal it, another gets the copy to wait for.
class Semaphore {
private:
    std::shared_ptr<const vkDefault::Semaphore> semaphore;

public:
    explicit Semaphore(VkDevice device);

    operator const VkSemaphore&() const;
};

using Semaphores = std::vector<Semaphore>;

// as a submit takes them
std::vector<VkSemaphore> handles(const Semaphores& semaphores);

}
#endif // MOON_UTILS_SEMAPHORE_H
