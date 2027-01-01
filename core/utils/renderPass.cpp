#include "renderPass.h"

#include "attachments.h"
#include "device.h"
#include "operations.h"
#include "swapChain.h"

namespace moon::utils {

namespace {

VkAttachmentDescription description(VkFormat format, bool stored = true, VkImageLayout finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
    VkAttachmentDescription description{};
        description.format = format;
        description.samples = VK_SAMPLE_COUNT_1_BIT;
        description.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        description.storeOp = stored ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        description.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        description.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        description.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        description.finalLayout = finalLayout;
    return description;
}

}

Framebuffers::Framebuffers(const Device& device, const RenderPass& renderPass, const std::vector<const Attachments*>& images) {
    CHECK_M(!images.empty(), std::string("[ Framebuffers::Framebuffers ] there are no images"));

    extent = images.front()->info().extent;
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

Framebuffers::Framebuffers(const Device& device, const RenderPass& renderPass, const SwapChain& swapChain)
    : clearValues(1), extent(swapChain.info().extent)
{
    for (uint32_t i = 0; i < swapChain.info().count; i++) {
        add(device, renderPass, { swapChain.imageView(ImageIndex(i)) });
    }
}

void Framebuffers::add(const Device& device, VkRenderPass renderPass, const std::vector<VkImageView>& views) {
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

const Extent& Framebuffers::getExtent() const {
    return extent;
}

RenderPass::RenderPass(vkDefault::RenderPass&& renderPass) : renderPass(std::move(renderPass)) {}

RenderPass RenderPass::color(const Device& device, const std::vector<const Attachments*>& images) {
    vkDefault::RenderPass::AttachmentDescriptions attachments;
    for (const auto* image : images) {
        attachments.push_back(description(image->format()));
    }

    vkDefault::RenderPass::SubpassDependencies dependencies;
    // it reads what the passes before have drawn
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().dstSubpass = 0;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // and the next ones read its images
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = 0;
        dependencies.back().dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    return RenderPass(vkDefault::RenderPass(device, attachments, vkDefault::subpassInfos(static_cast<uint32_t>(attachments.size())), dependencies));
}

RenderPass RenderPass::window(const Device& device, const SwapChain& swapChain) {
    vkDefault::RenderPass::SubpassDependencies dependencies;
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().dstSubpass = 0;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;   // where the frame waits for the image, see Submission
        dependencies.back().srcAccessMask = 0;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    return RenderPass(vkDefault::RenderPass(device, { description(swapChain.format(), true, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) }, vkDefault::subpassInfos(1), dependencies));
}

RenderPass RenderPass::depth(const Device& device) {
    vkDefault::SubpassInfos subpasses;
    subpasses.emplace_back().depth = { VkAttachmentReference{ 0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL } };

    return RenderPass(vkDefault::RenderPass(device, { description(image::depthFormat) }, subpasses, {}));
}

RenderPass RenderPass::deferred(const Device& device, const std::vector<LitImage>& lit, const std::vector<Image>& gBuffer, const Image& depth) {
    vkDefault::RenderPass::AttachmentDescriptions attachments;
    vkDefault::SubpassInfo geometry, light;

    for (const auto& image : lit) {
        light.out.push_back({ static_cast<uint32_t>(attachments.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });
        attachments.push_back(description(image.image->format()));
    }
    for (const auto& image : gBuffer) {
        const auto index = static_cast<uint32_t>(attachments.size());
        geometry.out.push_back({ index, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });
        light.in.push_back({ index, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL });
        attachments.push_back(description(image.image->format(), image.stored));
    }
    for (size_t i = 0; i < lit.size(); i++) {
        if (lit[i].emitted) geometry.out.push_back(light.out[i]);
    }
    const auto depthIndex = static_cast<uint32_t>(attachments.size());
    geometry.depth = { { depthIndex, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL } };
    light.in.push_back({ depthIndex, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL });
    light.depth = { { depthIndex, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL } };
    attachments.push_back(description(depth.image->format(), depth.stored));

    vkDefault::RenderPass::SubpassDependencies dependencies;
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().dstSubpass = 0;
        dependencies.back().srcStageMask =  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT| VK_PIPELINE_STAGE_HOST_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        dependencies.back().dstStageMask =  VK_PIPELINE_STAGE_VERTEX_INPUT_BIT|
                                            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT|
                                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|
                                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|
                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT|
                                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT|
                                            VK_ACCESS_UNIFORM_READ_BIT|
                                            VK_ACCESS_INDEX_READ_BIT|
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = 0;
        dependencies.back().dstSubpass = 1;
        dependencies.back().srcStageMask =  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
                                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|
                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask =  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|
                                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT|
                                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT|
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                                            VK_ACCESS_UNIFORM_READ_BIT;
    // the next pass of this kind may read the color and the depth of this one, both are sent to the queue at once
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = 1;
        dependencies.back().dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().srcStageMask =  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
                                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|
                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask =  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    return RenderPass(vkDefault::RenderPass(device, attachments, { geometry, light }, dependencies));
}

void RenderPass::begin(const FrameCommandBuffer& commandBuffer, const Framebuffers& framebuffers) const {
    begin(commandBuffer, framebuffers, commandBuffer.resourceIndex().get());
}

void RenderPass::begin(const CommandBuffer& commandBuffer, const Framebuffers& framebuffers, uint32_t index) const {
    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffers.framebuffers.at(index);
        renderPassInfo.renderArea.offset = {0,0};
        renderPassInfo.renderArea.extent = { framebuffers.extent.width, framebuffers.extent.height };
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
