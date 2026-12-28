#ifndef MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H
#define MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H

#include <vector>

#include <vulkan.h>

#include <utils/vkdefault.h>

#include <graphicsManager/graphicsInterface.h>

namespace moon::imguiGraphics {

class ImguiGraphics: public graphicsManager::GraphicsInterface {
private:
    VkInstance instance{VK_NULL_HANDLE};
    uint32_t imageCount{0};

    utils::vkDefault::DescriptorPool descriptorPool;

	bool isImGuilVulkanInit{ false };

    void setupImguiContext();

    utils::vkDefault::VkSemaphores prepare(utils::ResourceIndex resourceIndex, const utils::vkDefault::VkSemaphores& waitSemaphores) override;
    void drawInWindow(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) const override;

public:
    ImguiGraphics(VkInstance instance, uint32_t maxImageCount);
    ~ImguiGraphics() override;

    void reset() override;
};

} // moon::imguiGraphics

#endif // MOON_IMGUI_GRAPHICS_IMGUIGRAPHICS_H
