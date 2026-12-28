#ifndef MOON_GRAPHICS_MANAGER_WINDOWPASS_H
#define MOON_GRAPHICS_MANAGER_WINDOWPASS_H

#include <functional>

#include <vulkan.h>

#include <utils/vkdefault.h>
#include <utils/swapChain.h>
#include <utils/fence.h>
#include <utils/semaphore.h>
#include <utils/types.h>

namespace moon::graphicsManager {

// The last pass of a frame, into the image of the swapchain which goes to the screen.
class WindowPass
{
private:
    utils::vkDefault::ImageInfo      imageInfo;

    utils::vkDefault::RenderPass     renderPass;
    utils::vkDefault::Framebuffers   framebuffers;
    utils::vkDefault::CommandPool    commandPool;
    utils::vkDefault::CommandBuffers commandBuffers;
    utils::Semaphores                signalSemaphores;

    void createRenderPass(VkDevice device);
    void createFramebuffers(VkDevice device, const utils::SwapChain& swapChain);
    void createCommandBuffers(VkDevice device);
    void createSyncObjects(VkDevice device);

public:
    using Drawing = std::function<void(VkCommandBuffer)>;

    WindowPass() = default;
    WindowPass(VkDevice device, const utils::SwapChain& swapChain);

    VkRenderPass getRenderPass() const;

    // Records the pass with all that drawing puts into it and sends it to the queue, to begin after waitSemaphores.
    // The returned semaphore and the fence are signaled when the image is ready.
    utils::Semaphore draw(utils::ImageIndex imageIndex, const utils::Semaphores& waitSemaphores, const utils::Fence& fence, VkQueue queue, const Drawing& drawing) const;
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_WINDOWPASS_H
