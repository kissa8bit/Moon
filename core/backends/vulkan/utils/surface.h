#ifndef MOON_UTILS_SURFACE_H
#define MOON_UTILS_SURFACE_H

#include <vector>

#include <vulkan.h>

#include <utils/window.h>

// What of a window depends on the system, each of them has its own call.
namespace moon::utils::surface {

// the instance has to have them
std::vector<const char*> extensions();

VkResult create(VkInstance instance, const Window& window, VkSurfaceKHR* surface);

} // moon::utils::surface

#endif // MOON_UTILS_SURFACE_H
