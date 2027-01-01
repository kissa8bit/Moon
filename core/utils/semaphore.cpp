#include "semaphore.h"

#include "device.h"

namespace moon::utils {

Semaphore::Semaphore(const Device& device) : semaphore(std::make_shared<const vkDefault::Semaphore>(device)) {}

Semaphore::operator const VkSemaphore&() const {
    return *semaphore;
}

}
