#ifndef MOON_UTILS_RENDERPASS_H
#define MOON_UTILS_RENDERPASS_H

#include <vulkan.h>
#include <vector>

#include "commandBuffer.h"
#include "vkdefault.h"

namespace moon::utils {

class Attachments;
class SwapChain;
class RenderPass;

// The images a pass draws into, of each frame. Many of them may be made for one pass, a frame picks with begin which to
// draw into.
class Framebuffers {
private:
    vkDefault::Framebuffers framebuffers;
    std::vector<VkClearValue> clearValues;
    VkExtent2D extent{ 0, 0 };

    void add(VkDevice device, VkRenderPass renderPass, const std::vector<VkImageView>& views);

    friend class RenderPass;

public:
    Framebuffers() = default;
    // The images go in the order of the attachments of the pass, and all have one size and one number of frames.
    Framebuffers(VkDevice device, const RenderPass& renderPass, const std::vector<const Attachments*>& images);
    // the images of the window
    Framebuffers(VkDevice device, const RenderPass& renderPass, const SwapChain& swapChain);

    const VkExtent2D& getExtent() const;
};

// What kind of images a pass draws into, how they are cleared and kept, and its subpasses. What is drawn is recorded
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

public:
    RenderPass() = default;
    RenderPass(VkDevice device, const Description& description);

    // index is the number of the frame, or of the image of the window
    void begin(const CommandBuffer& commandBuffer, const Framebuffers& framebuffers, uint32_t index) const;
    void nextSubpass(const CommandBuffer& commandBuffer) const;
    void end(const CommandBuffer& commandBuffer) const;

    // the pipelines are made for it
    operator const VkRenderPass&() const;
};

// What pipelines are made for: the pass they draw in and the size of its images.
struct RenderTarget {
    const RenderPass* renderPass{ nullptr };
    VkExtent2D extent{ 0, 0 };
};

}
#endif // MOON_UTILS_RENDERPASS_H
