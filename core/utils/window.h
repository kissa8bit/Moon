#ifndef MOON_UTILS_WINDOW_H
#define MOON_UTILS_WINDOW_H

#include "imageInfo.h"

namespace moon::utils {

// Where the graphics is shown. The application makes it, by GLFW or by the system itself.
class Window {
public:
    virtual ~Window() = default;
    virtual Extent getFramebufferSize() const = 0;
    // as the system knows it: HWND of Windows, ANativeWindow* of Android
    virtual void* systemWindow() const = 0;
};

} // moon::utils

#endif // MOON_UTILS_WINDOW_H
