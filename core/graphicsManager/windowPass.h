#ifndef MOON_GRAPHICS_MANAGER_WINDOWPASS_H
#define MOON_GRAPHICS_MANAGER_WINDOWPASS_H

#include <functional>

#include <vulkan.h>

#include <utils/commandPool.h>
#include <utils/device.h>
#include <utils/renderPass.h>
#include <utils/swapChain.h>
#include <utils/fence.h>
#include <utils/queue.h>
#include <utils/semaphore.h>
#include <utils/types.h>

namespace moon::graphicsManager {

// The last pass of a frame, into the image of the swapchain which goes to the screen.
class WindowPass
{
private:
    utils::RenderPass                renderPass;
    utils::Framebuffers              framebuffers;
    utils::CommandPool               commandPool;
    utils::CommandBuffers            commandBuffers;
    utils::Semaphores                signalSemaphores;

    void createRenderPass(VkDevice device, const utils::SwapChain& swapChain);
    void createCommandBuffers(const utils::Device& device, uint32_t resourceCount);
    void createSyncObjects(VkDevice device, uint32_t imageCount);

public:
    using Drawing = std::function<void(const utils::FrameCommandBuffer&)>;

    WindowPass() = default;
    WindowPass(const utils::Device& device, const utils::SwapChain& swapChain, uint32_t resourceCount);

    const utils::RenderPass& getRenderPass() const;

    // Records the pass with all that drawing puts into it and sends it to the queue, to begin after waitSemaphores.
    // The returned semaphore and the fence are signaled when the image is ready.
    utils::Semaphore draw(utils::ResourceIndex resourceIndex, utils::ImageIndex imageIndex, const utils::Semaphores& waitSemaphores, const utils::Fence& fence, const utils::Queue& queue, const Drawing& drawing) const;
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_WINDOWPASS_H
