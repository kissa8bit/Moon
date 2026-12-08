#ifndef MOON_UTILS_SWAPCHAIN_H
#define MOON_UTILS_SWAPCHAIN_H

#include <vulkan.h>

#include "attachments.h"
#include "operations.h"
#include "device.h"
#include "types.h"

namespace moon::utils {

class SwapChain{
private:
    struct SwapChainAttachment {
        VkImage image{ VK_NULL_HANDLE };
        utils::vkDefault::ImageView imageView;
    };

    Window* window{ nullptr };
    const PhysicalDevice* device{ nullptr };
    VkSurfaceKHR surface{ VK_NULL_HANDLE };
    utils::vkDefault::ImageInfo imageInfo;

    utils::vkDefault::SwapchainKHR swapChainKHR;
    utils::vkDefault::CommandPool commandPool;
    std::vector<SwapChainAttachment> attachments;

public:
    SwapChain() = default;
    SwapChain(const SwapChain&) = delete;
    SwapChain& operator=(const SwapChain&) = delete;
    SwapChain(SwapChain&&) = delete;
    SwapChain& operator=(SwapChain&&) = delete;

    // No number asked: the least the surface allows plus one, so one image is drawn while the others wait.
    static constexpr uint32_t autoImageCount = 0;

    // imageCount is a wish: it is held between the least and the most the surface allows, and the driver
    // may make more still. info().Count says how many there are.
    VkResult reset(const PhysicalDevice* device, Window* window, VkSurfaceKHR surface, uint32_t imageCount = autoImageCount);
    VkResult present(VkSemaphore waitSemaphore, ImageIndex imageIndex) const;
    // before the surface goes away (a phone app goes to the background): nothing is presented until reset
    void release();

    operator const VkSwapchainKHR&() const;
    const VkImageView& imageView(ImageIndex imageIndex) const;

    utils::vkDefault::ImageInfo info() const;
    VkSurfaceKHR getSurface() const;
    Window* getWindow() const;

    VkResult acquireNextImage(VkSemaphore semaphore, ImageIndex& imageIndex) const;

    std::vector<uint32_t> makeScreenshot(ImageIndex imageIndex = ImageIndex(0)) const;
};

}
#endif // MOON_UTILS_SWAPCHAIN_H
