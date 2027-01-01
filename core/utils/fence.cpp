#include "fence.h"

#include "device.h"
#include "operations.h"

namespace moon::utils {

Fence::Fence(const Device& device) : device(device), fence(device) {}

void Fence::wait() const {
    CHECK(vkWaitForFences(device, 1, fence, VK_TRUE, UINT64_MAX));
}

void Fence::reset() const {
    CHECK(vkResetFences(device, 1, fence));
}

Fence::operator const VkFence&() const {
    return fence;
}

}
