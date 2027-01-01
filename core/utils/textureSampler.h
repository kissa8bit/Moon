#ifndef MOON_UTILS_TEXTURESAMPLER_H
#define MOON_UTILS_TEXTURESAMPLER_H

namespace moon::utils {

// How the shaders read a texture.
struct TextureSampler {
    enum class Filter {
        nearest,
        linear
    };
    enum class AddressMode {
        repeat,
        mirroredRepeat,
        clampToEdge
    };

    Filter magFilter{ Filter::linear };
    Filter minFilter{ Filter::linear };
    AddressMode addressModeU{ AddressMode::repeat };
    AddressMode addressModeV{ AddressMode::repeat };
    AddressMode addressModeW{ AddressMode::repeat };
};

} // moon::utils

#endif // MOON_UTILS_TEXTURESAMPLER_H
