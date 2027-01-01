#ifndef MOON_UTILS_IMAGEDESCRIPTION_H
#define MOON_UTILS_IMAGEDESCRIPTION_H

#include <vector>

namespace moon::utils {

// The settings of an image, each of its own type: ImageDescription::set tells them by it.

// What a pixel holds.
enum class Format {
    r8,
    rgba8,
    rgba8Srgb,      // colours: more steps for the dark ones, the shaders read and write them linear
    bgra8Srgb,      // the same in the order of the windows
    rgba16Float,
    rgba32Float,
    depth,
    depthStencil    // the depth and the marks, see Stencil
};

// What is done with an image.
enum class ImageUse {
    drawn,          // a render pass draws into it
    read,           // the shaders read it by a sampler
    input,          // the next subpass reads it, each pixel its own one
    written,        // the compute shaders write it
    copySource,
    copyTarget      // it is copied or cleared into
};
using ImageUses = std::vector<ImageUse>;

// What the shaders read out of the borders of an image.
enum class Outside {
    transparent,    // black
    edge            // the nearest pixel of the border
};

// What a pass begins with, the depth always begins with the farthest one.
struct ClearColor {
    float r{ 0.0f };
    float g{ 0.0f };
    float b{ 0.0f };
    float a{ 0.0f };
};

// What an image is, but its size. It can be kept, copied and changed. What is not set is as most of the images are: one pass
// draws into it, from the transparent black on, and the next ones read it.
class ImageDescription {
private:
    Format format{ Format::rgba8 };
    ImageUses uses{ ImageUse::drawn, ImageUse::read };
    Outside outside{ Outside::transparent };
    ClearColor clearColor;

    friend class Attachments;

public:
    // Each takes the place of what was set before.
    ImageDescription& set(Format value) { format = value; return *this; }
    ImageDescription& set(const ImageUses& value) { uses = value; return *this; }
    ImageDescription& set(Outside value) { outside = value; return *this; }
    ImageDescription& set(const ClearColor& value) { clearColor = value; return *this; }
};

} // moon::utils

#endif // MOON_UTILS_IMAGEDESCRIPTION_H
