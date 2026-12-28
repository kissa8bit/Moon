#include "windowPass.h"

#include <utils/attachments.h>
#include <utils/operations.h>

namespace moon::graphicsManager {

WindowPass::WindowPass(VkDevice device, const utils::SwapChain& swapChain)
    : imageInfo(swapChain.info())
{
    createRenderPass(device);
    createFramebuffers(device, swapChain);
    createCommandBuffers(device);
    createSyncObjects(device);
}

void WindowPass::createRenderPass(VkDevice device) {
    utils::vkDefault::RenderPass::AttachmentDescriptions attachments = {
        utils::Attachments::imageDescription(imageInfo.Format, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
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

    renderPass = utils::vkDefault::RenderPass(device, attachments, subpassInfos, dependencies);
}

void WindowPass::createFramebuffers(VkDevice device, const utils::SwapChain& swapChain){
    framebuffers.resize(imageInfo.Count);
    for (uint32_t i = 0; i < static_cast<uint32_t>(framebuffers.size()); i++) {
        const VkImageView iv = swapChain.imageView(utils::ImageIndex(i));
        VkFramebufferCreateInfo framebufferInfo{};
            framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebufferInfo.renderPass = renderPass;
            framebufferInfo.attachmentCount = 1;
            framebufferInfo.pAttachments = &iv;
            framebufferInfo.width = imageInfo.Extent.width;
            framebufferInfo.height = imageInfo.Extent.height;
            framebufferInfo.layers = 1;
        framebuffers.at(i) = utils::vkDefault::Framebuffer(device, framebufferInfo);
    }
}

void WindowPass::createCommandBuffers(VkDevice device){
    commandPool = utils::vkDefault::CommandPool(device);
    commandBuffers = commandPool.allocateCommandBuffers(imageInfo.Count);
}

void WindowPass::createSyncObjects(VkDevice device) {
    for (uint32_t i = 0; i < imageInfo.Count; i++) {
        signalSemaphores.emplace_back(device);
    }
}

VkRenderPass WindowPass::getRenderPass() const {
    return renderPass;
}

utils::Semaphore WindowPass::draw(utils::ImageIndex imageIndex, const utils::Semaphores& waitSemaphores, const utils::Fence& fence, VkQueue queue, const Drawing& drawing) const {
    const auto& commandBuffer = commandBuffers.at(imageIndex.get());
    CHECK(commandBuffer.reset());
    CHECK(commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));

    const VkClearValue clearValue{};
    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffers.at(imageIndex.get());
        renderPassInfo.renderArea.offset = {0,0};
        renderPassInfo.renderArea.extent = imageInfo.Extent;
        renderPassInfo.clearValueCount = 1;
        renderPassInfo.pClearValues = &clearValue;

    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
    drawing(commandBuffer);
    vkCmdEndRenderPass(commandBuffer);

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
