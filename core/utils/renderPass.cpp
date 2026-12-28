#include "renderPass.h"

#include "attachments.h"
#include "operations.h"
#include "swapChain.h"

namespace moon::utils {

RenderPass::RenderPass(VkDevice device, const Description& description, const std::vector<const Attachments*>& images)
    : renderPass(device, description.attachments, description.subpasses, description.dependencies)
{
    CHECK_M(!images.empty() && images.size() == description.attachments.size(), std::string("[ RenderPass::RenderPass ] each attachment must have its images"));

    extent = images.front()->info().Extent;
    for (const auto* image : images) {
        clearValues.push_back(image->clearValue());
    }

    for (uint32_t i = 0; i < images.front()->count(); i++) {
        std::vector<VkImageView> views;
        for (const auto* image : images) {
            views.push_back(image->imageView(i));
        }
        addFramebuffer(device, views);
    }
}

RenderPass::RenderPass(VkDevice device, const Description& description, const SwapChain& swapChain)
    : renderPass(device, description.attachments, description.subpasses, description.dependencies), clearValues(1), extent(swapChain.info().Extent)
{
    for (uint32_t i = 0; i < swapChain.info().Count; i++) {
        addFramebuffer(device, { swapChain.imageView(ImageIndex(i)) });
    }
}

void RenderPass::addFramebuffer(VkDevice device, const std::vector<VkImageView>& views) {
    VkFramebufferCreateInfo framebufferInfo{};
        framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebufferInfo.renderPass = renderPass;
        framebufferInfo.attachmentCount = static_cast<uint32_t>(views.size());
        framebufferInfo.pAttachments = views.data();
        framebufferInfo.width = extent.width;
        framebufferInfo.height = extent.height;
        framebufferInfo.layers = 1;
    framebuffers.emplace_back(device, framebufferInfo);
}

void RenderPass::begin(VkCommandBuffer commandBuffer, uint32_t index) const {
    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffers.at(index);
        renderPassInfo.renderArea.offset = {0,0};
        renderPassInfo.renderArea.extent = extent;
        renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
        renderPassInfo.pClearValues = clearValues.data();
    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
}

void RenderPass::nextSubpass(VkCommandBuffer commandBuffer) const {
    vkCmdNextSubpass(commandBuffer, VK_SUBPASS_CONTENTS_INLINE);
}

void RenderPass::end(VkCommandBuffer commandBuffer) const {
    vkCmdEndRenderPass(commandBuffer);
}

RenderPass::operator const VkRenderPass&() const {
    return renderPass;
}

}
