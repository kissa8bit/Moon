#ifndef MOON_UTILS_RENDERPASS_H
#define MOON_UTILS_RENDERPASS_H

#include <vulkan.h>
#include <vector>

#include "commandBuffer.h"
#include "vkdefault.h"

namespace moon::utils {

class Device;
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

    void add(const Device& device, VkRenderPass renderPass, const std::vector<VkImageView>& views);

    friend class RenderPass;

public:
    Framebuffers() = default;
    // The images go in the order of the attachments of the pass, and all have one size and one number of frames.
    Framebuffers(const Device& device, const RenderPass& renderPass, const std::vector<const Attachments*>& images);
    // the images of the window
    Framebuffers(const Device& device, const RenderPass& renderPass, const SwapChain& swapChain);

    const VkExtent2D& getExtent() const;
};

// What kind of images a pass draws into, how they are cleared and kept, and what it waits for. The images themselves are
// in Framebuffers, they go there in the order they have here. What is drawn is recorded between begin and end by its owner.
//
// The passes are made by the functions below, one for each kind of them. The images are cleared before a pass, and the
// shaders read them after it.
class RenderPass {
private:
    vkDefault::RenderPass renderPass;

    explicit RenderPass(vkDefault::RenderPass&& renderPass);

public:
    struct Image {
        const Attachments* image{ nullptr };
        bool stored{ true };    // somebody reads it after the pass
    };

    // draws into all the images at once
    static RenderPass color(const Device& device, const std::vector<const Attachments*>& images);
    // the image goes to the screen
    static RenderPass window(const Device& device, const SwapChain& swapChain);
    // only the depth, for the shadows: into the images of DepthMap
    static RenderPass depth(const Device& device);
    // An image the light is gathered in.
    struct LitImage {
        const Attachments* image{ nullptr };
        bool emitted{ false };  // the geometry begins it by the light it emits itself
    };
    // Of two subpasses: the geometry goes into the G-buffer and the depth, then the light reads them, each pixel only its
    // own ones, and goes into the lit images. The order of the images: lit, gBuffer, depth. The shaders of the geometry
    // write the G-buffer and after it the emitted images, those of the light have the G-buffer and the depth after it as
    // their input attachments.
    static RenderPass deferred(const Device& device, const std::vector<LitImage>& lit, const std::vector<Image>& gBuffer, const Image& depth);

    RenderPass() = default;

    // the framebuffer of the frame, or the one by the index, as for the images of the window
    void begin(const FrameCommandBuffer& commandBuffer, const Framebuffers& framebuffers) const;
    void begin(const CommandBuffer& commandBuffer, const Framebuffers& framebuffers, uint32_t index) const;
    void nextSubpass(const CommandBuffer& commandBuffer) const;
    void end(const CommandBuffer& commandBuffer) const;

    // the pipelines are made for it
    operator const VkRenderPass&() const;
};

// What pipelines are made for: the pass they draw in, the size of its images and which of its subpasses it is.
struct RenderTarget {
    const RenderPass* renderPass{ nullptr };
    VkExtent2D extent{ 0, 0 };
    uint32_t subpass{ 0 };
};

}
#endif // MOON_UTILS_RENDERPASS_H
