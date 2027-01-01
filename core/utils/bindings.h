#ifndef MOON_UTILS_BINDINGS_H
#define MOON_UTILS_BINDINGS_H

#include <cstdint>
#include <vector>

namespace moon::utils {

// One place of a set: what lies there and which shaders see it.
struct Binding {
    enum Type {
        uniformBuffer,
        storageBuffer,
        texture,            // an image read by a sampler
        writtenTexture,     // the same of an image that shaders write as well
        storageImage,       // read and written by pixels, without a sampler
        attachment,         // what the same render pass has drawn, read at the same pixel only
        depthAttachment
    };
    enum Stage : uint32_t {
        vertex = 1,
        fragment = 2,
        compute = 4
    };

    Type type;
    uint32_t stages;        // of Stage
    uint32_t count{ 1 };    // more than one - an array

    bool operator==(const Binding&) const = default;
};

// The places of a set, by their numbers in the shader.
using Bindings = std::vector<Binding>;

} // moon::utils

#endif // MOON_UTILS_BINDINGS_H
