#include "renderPass.h"

#include "attachments.h"
#include "operations.h"
#include "swapChain.h"

namespace moon::utils {

Framebuffers::Framebuffers(VkDevice device, const RenderPass& renderPass, const std::vector<const Attachments*>& images) {
    CHECK_M(!images.empty(), std::string("[ Framebuffers::Framebuffers ] there are no images"));

    extent = images.front()->info().Extent;
    for (const auto* image : images) {
        clearValues.push_back(image->clearValue());
    }

    for (uint32_t i = 0; i < images.front()->count(); i++) {
        std::vector<VkImageView> views;
        for (const auto* image : images) {
            views.push_back(image->imageView(i));
        }
        add(device, renderPass, views);
    }
}

Framebuffers::Framebuffers(VkDevice device, const RenderPass& renderPass, const SwapChain& swapChain)
    : clearValues(1), extent(swapChain.info().Extent)
{
    for (uint32_t i = 0; i < swapChain.info().Count; i++) {
        add(device, renderPass, { swapChain.imageView(ImageIndex(i)) });
    }
}

void Framebuffers::add(VkDevice device, VkRenderPass renderPass, const std::vector<VkImageView>& views) {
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

const VkExtent2D& Framebuffers::getExtent() const {
    return extent;
}

RenderPass::RenderPass(VkDevice device, const Description& description)
    : renderPass(device, description.attachments, description.subpasses, description.dependencies)
{}

void RenderPass::begin(const CommandBuffer& commandBuffer, const Framebuffers& framebuffers, uint32_t index) const {
    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffers.framebuffers.at(index);
        renderPassInfo.renderArea.offset = {0,0};
        renderPassInfo.renderArea.extent = framebuffers.extent;
        renderPassInfo.clearValueCount = static_cast<uint32_t>(framebuffers.clearValues.size());
        renderPassInfo.pClearValues = framebuffers.clearValues.data();
    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
}

void RenderPass::nextSubpass(const CommandBuffer& commandBuffer) const {
    vkCmdNextSubpass(commandBuffer, VK_SUBPASS_CONTENTS_INLINE);
}

void RenderPass::end(const CommandBuffer& commandBuffer) const {
    vkCmdEndRenderPass(commandBuffer);
}

RenderPass::operator const VkRenderPass&() const {
    return renderPass;
}

}
