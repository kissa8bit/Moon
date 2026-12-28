#include "windowPass.h"

#include <utils/attachments.h>

namespace moon::graphicsManager {

WindowPass::WindowPass(const utils::Device& device, const utils::SwapChain& swapChain, uint32_t resourceCount)
{
    createRenderPass(device, swapChain);
    createCommandBuffers(device, resourceCount);
    createSyncObjects(device, swapChain.info().Count);
}

void WindowPass::createRenderPass(VkDevice device, const utils::SwapChain& swapChain) {
    utils::vkDefault::RenderPass::AttachmentDescriptions attachments = {
        utils::Attachments::imageDescription(swapChain.info().Format, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
    };

    utils::vkDefault::SubpassInfos subpassInfos = utils::vkDefault::subpassInfos(static_cast<uint32_t>(attachments.size()));

    utils::vkDefault::RenderPass::SubpassDependencies dependencies;
    dependencies.push_back(VkSubpassDependency{});
    dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies.back().dstSubpass = 0;
    dependencies.back().srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;   // where draw waits for the semaphores
    dependencies.back().srcAccessMask = 0;
    dependencies.back().dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies.back().dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    renderPass = utils::RenderPass(device, { attachments, subpassInfos, dependencies });
    framebuffers = utils::Framebuffers(device, renderPass, swapChain);
}

void WindowPass::createCommandBuffers(const utils::Device& device, uint32_t resourceCount){
    commandPool = utils::CommandPool(device, resourceCount);
    commandBuffers = commandPool.allocate();
}

void WindowPass::createSyncObjects(VkDevice device, uint32_t imageCount) {
    for (uint32_t i = 0; i < imageCount; i++) {
        signalSemaphores.emplace_back(device);
    }
}

const utils::RenderPass& WindowPass::getRenderPass() const {
    return renderPass;
}

utils::Semaphore WindowPass::draw(utils::ResourceIndex resourceIndex, utils::ImageIndex imageIndex, const utils::Semaphores& waitSemaphores, const utils::Fence& fence, const utils::Queue& queue, const Drawing& drawing) const {
    const auto& commandBuffer = commandBuffers[resourceIndex];
    commandBuffer.beginOnce();

    renderPass.begin(commandBuffer, framebuffers, imageIndex.get());
    drawing(commandBuffer);
    renderPass.end(commandBuffer);

    commandBuffer.end();

    const auto& signalSemaphore = signalSemaphores.at(imageIndex.get());
    queue.submit({ .commandBuffers = { commandBuffer }, .wait = waitSemaphores, .waitStages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, .signal = { signalSemaphore } }, fence);

    return signalSemaphore;
}

} // moon::graphicsManager
