// before the first vulkan.h: it declares the calls of the system by them
#if defined(_WIN32)
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#elif defined(__ANDROID__)
#define VK_USE_PLATFORM_ANDROID_KHR
#else
#error "surface.cpp: no surface of Vulkan for the windows of this system yet"
#endif

#include "surface.h"

namespace moon::utils {

#if defined(_WIN32)

std::vector<const char*> surface::extensions() {
    return { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME };
}

VkResult surface::create(VkInstance instance, const Window& window, VkSurfaceKHR* surface) {
    VkWin32SurfaceCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
        info.hinstance = GetModuleHandle(nullptr);
        info.hwnd = static_cast<HWND>(window.systemWindow());
    return vkCreateWin32SurfaceKHR(instance, &info, nullptr, surface);
}

#elif defined(__ANDROID__)

std::vector<const char*> surface::extensions() {
    return { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME };
}

VkResult surface::create(VkInstance instance, const Window& window, VkSurfaceKHR* surface) {
    VkAndroidSurfaceCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
        info.window = static_cast<ANativeWindow*>(window.systemWindow());
    return vkCreateAndroidSurfaceKHR(instance, &info, nullptr, surface);
}

#endif

} // moon::utils
