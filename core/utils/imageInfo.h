#ifndef MOON_UTILS_IMAGEINFO_H
#define MOON_UTILS_IMAGEINFO_H

#include <cstdint>

namespace moon::utils {

// in pixels
struct Extent {
    uint32_t width{ 0 };
    uint32_t height{ 0 };
};

// Of the images there is one of for each frame: how many of them and of what size. What they are is ImageDescription.
struct ImageInfo {
    uint32_t count{ 0 };
    Extent extent;
};

} // moon::utils

#endif // MOON_UTILS_IMAGEINFO_H
