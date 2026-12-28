#include "semaphore.h"

namespace moon::utils {

Semaphore::Semaphore(VkDevice device) : semaphore(std::make_shared<const vkDefault::Semaphore>(device)) {}

Semaphore::operator const VkSemaphore&() const {
    return *semaphore;
}

}
