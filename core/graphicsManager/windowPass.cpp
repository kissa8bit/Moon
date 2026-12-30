#include "windowPass.h"

namespace moon::graphicsManager {

WindowPass::WindowPass(const utils::Device& device, const utils::SwapChain& swapChain)
    : renderPass(utils::RenderPass::window(device, swapChain.info().Format)),
      framebuffers(device, renderPass, swapChain)
{}

utils::RenderTarget WindowPass::getTarget() const {
    return { &renderPass, framebuffers.getExtent() };
}

void WindowPass::begin(const utils::FrameCommandBuffer& commandBuffer, utils::ImageIndex imageIndex) const {
    renderPass.begin(commandBuffer, framebuffers, imageIndex.get());
}

void WindowPass::end(const utils::FrameCommandBuffer& commandBuffer) const {
    renderPass.end(commandBuffer);
}

} // moon::graphicsManager
