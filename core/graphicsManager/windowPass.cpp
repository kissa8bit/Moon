#include "windowPass.h"

#include <utils/attachments.h>
#include <utils/operations.h>

namespace moon::graphicsManager {

WindowPass::WindowPass(VkDevice device, const utils::SwapChain& swapChain)
{
    createRenderPass(device, swapChain);
    createCommandBuffers(device, swapChain.info().Count);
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

void WindowPass::createCommandBuffers(VkDevice device, uint32_t imageCount){
    commandPool = utils::vkDefault::CommandPool(device);
    commandBuffers = commandPool.allocateCommandBuffers(imageCount);
}

void WindowPass::createSyncObjects(VkDevice device, uint32_t imageCount) {
    for (uint32_t i = 0; i < imageCount; i++) {
        signalSemaphores.emplace_back(device);
    }
}

const utils::RenderPass& WindowPass::getRenderPass() const {
    return renderPass;
}

utils::Semaphore WindowPass::draw(utils::ImageIndex imageIndex, const utils::Semaphores& waitSemaphores, const utils::Fence& fence, VkQueue queue, const Drawing& drawing) const {
    const auto& commandBuffer = commandBuffers.at(imageIndex.get());
    CHECK(commandBuffer.reset());
    CHECK(commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));

    renderPass.begin(commandBuffer, framebuffers, imageIndex.get());
    drawing(commandBuffer);
    renderPass.end(commandBuffer);

    CHECK(commandBuffer.end());

    const auto wait = utils::handles(waitSemaphores);
    const std::vector<VkPipelineStageFlags> waitStages(wait.size(), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    const VkCommandBuffer submitted = commandBuffer;
    const auto& signalSemaphore = signalSemaphores.at(imageIndex.get());

    VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = static_cast<uint32_t>(wait.size());
        submitInfo.pWaitSemaphores = wait.data();
        submitInfo.pWaitDstStageMask = waitStages.data();
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &submitted;
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = &static_cast<const VkSemaphore&>(signalSemaphore);
    CHECK(vkQueueSubmit(queue, 1, &submitInfo, fence));

    return signalSemaphore;
}

} // moon::graphicsManager
