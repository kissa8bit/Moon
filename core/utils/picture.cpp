#include "picture.h"

#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#endif

#include <stdexcept>

namespace moon::utils {

Picture::Picture(const std::filesystem::path& path) : pixels(nullptr, &stbi_image_free) {
    int width = 0, height = 0, channels = 0;
    pixels.reset(stbi_load(path.string().c_str(), &width, &height, &channels, STBI_rgb_alpha));
    if (!pixels) throw std::runtime_error("[ Texture ] failed to load " + path.string());
    extent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height) };
}

} // moon::utils
