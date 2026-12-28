#ifndef MOON_UTILS_RENDERPASS_H
#define MOON_UTILS_RENDERPASS_H

#include <vulkan.h>
#include <vector>

#include "vkdefault.h"

namespace moon::utils {

class Attachments;
class SwapChain;

// Where a pass draws: the images of each frame, how they are cleared and kept, the subpasses. What is drawn is recorded
// between begin and end by its owner.
class RenderPass {
public:
    struct Description {
        vkDefault::RenderPass::AttachmentDescriptions attachments;
        vkDefault::SubpassInfos subpasses;
        vkDefault::RenderPass::SubpassDependencies dependencies;
    };

private:
    vkDefault::RenderPass renderPass;
    vkDefault::Framebuffers framebuffers;
    std::vector<VkClearValue> clearValues;
    VkExtent2D extent{ 0, 0 };

    void addFramebuffer(VkDevice device, const std::vector<VkImageView>& views);

public:
    RenderPass() = default;
    // The images go in the order of the attachments of the description, and all have one size and one number of frames.
    RenderPass(VkDevice device, const Description& description, const std::vector<const Attachments*>& images);
    // into the images of the window
    RenderPass(VkDevice device, const Description& description, const SwapChain& swapChain);

    // index says into which of the images: it is the number of the frame, or of the image of the window
    void begin(VkCommandBuffer commandBuffer, uint32_t index) const;
    void nextSubpass(VkCommandBuffer commandBuffer) const;
    void end(VkCommandBuffer commandBuffer) const;

    // the pipelines are made for it
    operator const VkRenderPass&() const;
};

}
#endif // MOON_UTILS_RENDERPASS_H
