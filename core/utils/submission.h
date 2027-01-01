#ifndef MOON_UTILS_SUBMISSION_H
#define MOON_UTILS_SUBMISSION_H

#include <vector>

#include <utils/commandBuffer.h>
#include <utils/semaphore.h>

namespace moon::utils {

// Which of the commands sent wait for the semaphores, the others may go before.
enum class Waiting {
    all,
    copies,
    imageReads      // the shaders which read images of others: the fragment and the compute ones
};

// What is sent to a queue at once.
struct Submission {
    std::vector<CommandBuffer> commandBuffers;
    Semaphores wait;
    Waiting waiting{ Waiting::imageReads };
    Semaphores signal;
};

} // moon::utils

#endif // MOON_UTILS_SUBMISSION_H
