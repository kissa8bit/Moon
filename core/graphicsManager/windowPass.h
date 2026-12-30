#ifndef MOON_GRAPHICS_MANAGER_WINDOWPASS_H
#define MOON_GRAPHICS_MANAGER_WINDOWPASS_H

#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/renderPass.h>
#include <utils/swapChain.h>
#include <utils/types.h>

namespace moon::graphicsManager {

// The last pass of a frame, into the image of the swapchain which goes to the screen. What is drawn is recorded between
// begin and end.
class WindowPass
{
private:
    utils::RenderPass   renderPass;
    utils::Framebuffers framebuffers;

public:
    WindowPass() = default;
    WindowPass(const utils::Device& device, const utils::SwapChain& swapChain);

    // for the pipelines which draw into the window; the pass in it is of this object
    utils::RenderTarget getTarget() const;

    void begin(const utils::FrameCommandBuffer& commandBuffer, utils::ImageIndex imageIndex) const;
    void end(const utils::FrameCommandBuffer& commandBuffer) const;
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_WINDOWPASS_H
