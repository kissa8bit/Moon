#ifndef MOON_UTILS_WINDOW_H
#define MOON_UTILS_WINDOW_H

#include <vulkan.h>
#include <vector>

#include "imageInfo.h"

namespace moon::utils {

class Window {
public:
	virtual ~Window() = default;
	virtual Extent getFramebufferSize() const = 0;
	virtual VkResult createSurface(VkInstance instance, VkSurfaceKHR* surface) const = 0;
	virtual std::vector<const char*> getExtensions() const = 0;
};

}

#endif // MOON_UTILS_WINDOW_H