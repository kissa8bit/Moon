#ifndef MOON_UTILS_SWAPCHAIN_H
#define MOON_UTILS_SWAPCHAIN_H

#include <vulkan.h>

#include "attachments.h"
#include "operations.h"
#include "device.h"
#include "instance.h"
#include "result.h"
#include "semaphore.h"
#include "types.h"

namespace moon::utils {

class SwapChain{
private:
    struct SwapChainAttachment {
        VkImage image{ VK_NULL_HANDLE };
        utils::vkDefault::ImageView imageView;
    };

    const PhysicalDevice* device{ nullptr };
    utils::vkDefault::ImageInfo imageInfo;
    VkFormat imageFormat{ VK_FORMAT_UNDEFINED };

    utils::vkDefault::Surface surface;
    utils::vkDefault::SwapchainKHR swapChainKHR;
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
    // The surface of the window is made with the first reset, or the first one after release.
    void reset(const Instance& instance, const PhysicalDevice* device, Window* window, uint32_t imageCount = autoImageCount);
    WindowResult present(const Semaphore& waitSemaphore, ImageIndex imageIndex);
    // before the window loses its surface (a phone app goes to the background): nothing is presented until reset
    void release();

    const VkImageView& imageView(ImageIndex imageIndex) const;

    utils::vkDefault::ImageInfo info() const;
    VkFormat format() const;

    // There is no image if the result is outdated.
    WindowResult acquireNextImage(const Semaphore& semaphore, ImageIndex& imageIndex);

    std::vector<uint32_t> makeScreenshot(ImageIndex imageIndex = ImageIndex(0)) const;
};

}
#endif // MOON_UTILS_SWAPCHAIN_H
