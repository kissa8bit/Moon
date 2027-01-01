#ifndef MOON_UTILS_PICTURE_H
#define MOON_UTILS_PICTURE_H

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "imageInfo.h"

namespace moon::utils {

using Paths = std::vector<std::filesystem::path>;

// Read from a file, four bytes for each pixel.
struct Picture {
    Extent extent;
    std::unique_ptr<uint8_t, void(*)(void*)> pixels;

    explicit Picture(const std::filesystem::path& path);
};

} // moon::utils

#endif // MOON_UTILS_PICTURE_H
