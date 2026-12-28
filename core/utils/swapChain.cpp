#include "swapChain.h"
#include "buffer.h"

#include <algorithm>
#include <cstring>

namespace moon::utils {

void SwapChain::reset(const Instance& instance, const PhysicalDevice* pdevice, Window* window, uint32_t imageCount){
    CHECK_M(window, "[ SwapChain::reset ] window is nullptr");
    device = pdevice;

    if (surface == VK_NULL_HANDLE) {
        surface = utils::vkDefault::Surface(instance, window);
        CHECK_M(device->presentSupport(surface), "[ SwapChain::reset ] device doesn't support present");
    }

    swapChain::SupportDetails supportDetails = swapChain::queryingSupport(*device, surface);
    VkSurfaceFormatKHR surfaceFormat = swapChain::queryingSurfaceFormat(supportDetails.formats);
    const VkSurfaceCapabilitiesKHR& capabilities = supportDetails.capabilities;

    imageInfo.Count = imageCount == autoImageCount ? swapChain::queryingSupportImageCount(*device, surface) : imageCount;
    imageInfo.Count = std::max(imageInfo.Count, capabilities.minImageCount);
    if (capabilities.maxImageCount > 0) {
        imageInfo.Count = std::min(imageInfo.Count, capabilities.maxImageCount);
    }
    imageInfo.Extent = swapChain::queryingExtent(window, capabilities);
    imageInfo.Format = surfaceFormat.format;

    std::vector<uint32_t> queueFamilyIndices = { 0 };
    CHECK(swapChainKHR.reset(device->device(), imageInfo, supportDetails, queueFamilyIndices, surface, surfaceFormat));

    attachments.clear();
    for (const auto& image: swapChainKHR.images()){
        attachments.emplace_back();
        auto& attachment = attachments.back();
        attachment.image = image;
        attachment.imageView = utils::vkDefault::ImageView(device->device(), attachment.image, VK_IMAGE_VIEW_TYPE_2D, surfaceFormat.format, VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1);
    }
    // Everything after (framebuffers, command buffers per image) goes by the images there are.
    imageInfo.Count = static_cast<uint32_t>(attachments.size());
    commandPool = utils::vkDefault::CommandPool(device->device());
}

WindowResult SwapChain::present(const Semaphore& waitSemaphore, ImageIndex imageIndex) {
    const VkSwapchainKHR sc = swapChainKHR;
    const uint32_t idx = static_cast<uint32_t>(imageIndex);

    VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = &static_cast<const VkSemaphore&>(waitSemaphore);
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = &sc;
        presentInfo.pImageIndices = &idx;

    return vkQueuePresentKHR(device->device()(0, 0), &presentInfo);
}

void SwapChain::release() {
    attachments.clear();
    swapChainKHR.destroy();
    surface = utils::vkDefault::Surface();
}

const VkImageView& SwapChain::imageView(ImageIndex imageIndex) const {
    return attachments[static_cast<uint32_t>(imageIndex)].imageView;
}

utils::vkDefault::ImageInfo SwapChain::info() const { return imageInfo;}

WindowResult SwapChain::acquireNextImage(const Semaphore& semaphore, ImageIndex& imageIndex)
{
    uint32_t u32ImageIndex{};
    const VkResult code = vkAcquireNextImageKHR(device->device(), swapChainKHR, UINT64_MAX, semaphore, VK_NULL_HANDLE, &u32ImageIndex);
    imageIndex = ImageIndex(u32ImageIndex);
    // the suboptimal one is there and may be drawn, present will tell of the window again
    return code == VK_SUBOPTIMAL_KHR ? VK_SUCCESS : code;
}

std::vector<uint32_t> SwapChain::makeScreenshot(ImageIndex imageIndex) const {
    device->device().waitIdle().check();

    std::vector<uint32_t> buffer(imageInfo.Extent.height * imageInfo.Extent.width, 0);

    Buffer cache(*device, device->device(), sizeof(uint32_t) * imageInfo.Extent.width * imageInfo.Extent.height, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    VkCommandBuffer commandBuffer = singleCommandBuffer::create(device->device(), commandPool);
    texture::transitionLayout(commandBuffer, attachments.at(static_cast<uint32_t>(imageIndex)).image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_REMAINING_MIP_LEVELS, 0, 1);
    texture::copy(commandBuffer, attachments.at(static_cast<uint32_t>(imageIndex)).image, cache, { imageInfo.Extent.width, imageInfo.Extent.height, 1}, 1);
    texture::transitionLayout(commandBuffer, attachments.at(static_cast<uint32_t>(imageIndex)).image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_REMAINING_MIP_LEVELS, 0, 1);
    singleCommandBuffer::submit(device->device(), device->device()(0,0), commandPool, &commandBuffer);

    CHECK_M(cache.map() != nullptr, std::string("[ SwapChain::makeScreenshot ] cache buffer not mapped"));
    std::memcpy(buffer.data(), cache.map(), cache.size());

    return buffer;
}

}
