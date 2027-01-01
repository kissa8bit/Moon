#ifndef MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H
#define MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H

#include <vector>

#include <vulkan.h>

#include <utils/vkdefault.h>

#include <graphicsManager/graphicsInterface.h>

namespace moon::imguiGraphics {

// What imgui draws, over the graphics linked before. Its input is not from here: an application takes it from GLFW or gives
// it itself.
class ImguiGraphics: public graphicsManager::GraphicsInterface {
private:
    utils::vkDefault::DescriptorPool descriptorPool;

	bool isImGuilVulkanInit{ false };

    void setupImguiContext();

    utils::Semaphores prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores) override;
    void drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const override;

public:
    ImguiGraphics();
    ~ImguiGraphics() override;

    void reset() override;

    // every frame, before anything of imgui
    void newFrame() const;
    // The fonts of the atlas are others now. Waits for the device, the ones of before go.
    void updateFonts() const;
};

} // moon::imguiGraphics

#endif // MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H
