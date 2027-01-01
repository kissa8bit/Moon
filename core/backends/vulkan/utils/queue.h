#ifndef MOON_UTILS_QUEUE_H
#define MOON_UTILS_QUEUE_H

#include <vulkan.h>

#include <utils/submission.h>

namespace moon::utils {

class Fence;

// Where the device takes its work from. It is in its device: a copy is the same queue.
class Queue {
private:
    VkQueue queue{ VK_NULL_HANDLE };

    void submit(const Submission& submission, VkFence fence) const;

public:
    Queue() = default;
    explicit Queue(VkQueue queue);

    void submit(const Submission& submission) const;
    // the fence is signaled when all of it is done
    void submit(const Submission& submission, const Fence& fence) const;
    void waitIdle() const;

    operator VkQueue() const;
};

}
#endif // MOON_UTILS_QUEUE_H
