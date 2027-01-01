#ifndef MOON_UTILS_COMMANDTYPES_H
#define MOON_UTILS_COMMANDTYPES_H

#include <cstdint>

namespace moon::utils {

// What the commands of CommandBuffer take.

enum class IndexType {
    uint16,
    uint32
};

// what CommandBuffer::drawIndirect reads from the buffer
struct DrawArguments {
    uint32_t vertexCount{ 0 };
    uint32_t instanceCount{ 0 };
    uint32_t firstVertex{ 0 };
    uint32_t firstInstance{ 0 };
};

// What an image is ready for. The commands turn it from one to another, a render pass leaves its images ready to be read.
enum class ImageState {
    unknown,        // what was in it is dropped
    read,           // by the shaders
    written,        // by the compute shaders, they may read it as well
    copySource,
    copyTarget,
    shown           // in the window
};

} // moon::utils

#endif // MOON_UTILS_COMMANDTYPES_H
