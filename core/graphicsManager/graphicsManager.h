#ifndef GRAPHICSMANAGER_GRAPHICSMANAGER_H
#define GRAPHICSMANAGER_GRAPHICSMANAGER_H

#include <vulkan.h>

#include <utils/operations.h>
#include <utils/device.h>
#include <utils/swapChain.h>
#include <utils/types.h>

#include "graphicsInterface.h"
#include "graphicsLayers.h"
#include "graphicsLinker.h"

namespace moon::graphicsManager {

class GraphicsManager
{
private:
    const std::vector<const char*>          validationLayers{"VK_LAYER_KHRONOS_validation"};
    const std::vector<std::string>          deviceExtensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};

    utils::vkDefault::Instance              instance;
    utils::vkDefault::DebugUtilsMessenger   debugMessenger;
    utils::vkDefault::Surface               surface;

    moon::utils::PhysicalDevice::Map        devices;
    moon::utils::PhysicalDevice*            activeDevice{nullptr};
    moon::utils::SwapChain                  swapChainKHR;

    GraphicsLayers                          layers;
    GraphicsLinker                          linker;

    utils::vkDefault::Semaphores            availableSemaphores;
    utils::vkDefault::Fences                fences;

    utils::ImageIndex imageIndex{0};
    uint32_t imageCount{0};     // asked for; the swapchain says how many there are
    utils::ResourceIndex resourceIndex{0};
    uint32_t resourceCount{0};

    VkResult createInstance(utils::Window* window);
    VkResult createDevice(const VkPhysicalDeviceFeatures& deviceFeatures = {});
    VkResult createSurface(utils::Window* window);
    VkResult createSwapChain(utils::Window * window, uint32_t imageCount);
    VkResult createLinker();
    VkResult createSyncObjects();

    void attach(GraphicsInterface* graphics);

public:
    // As imageCount: as many swapchain images as the surface suits best (see utils::SwapChain::reset).
    static constexpr uint32_t autoImageCount = utils::SwapChain::autoImageCount;

    GraphicsManager(utils::Window* window, uint32_t imageCount = autoImageCount, uint32_t resourceCount = 1, const VkPhysicalDeviceFeatures& deviceFeatures = {});
    // the modules and the linker keep its address
    GraphicsManager(const GraphicsManager&) = delete;
    GraphicsManager& operator=(const GraphicsManager&) = delete;
    ~GraphicsManager();

    VkInstance              getInstance() const;
    VkExtent2D              getImageExtent() const;
    utils::ResourceIndex    getResourceIndex() const;
    uint32_t                getResourceCount() const;
    utils::ImageIndex       getImageIndex() const;
    uint32_t                getImageCount() const;  // the images the swapchain has, not the ones asked for

    void setDevice(utils::PhysicalDevice::Index deviceIndex);

    // Links the module to the manager: it is drawn over those linked before, or where the returned layer is told to be:
    //     app.setGraphics(&game);
    //     app.setGraphics(&panel);
    //     app.setGraphics(&preview).above(&game);
    // One linked already stays as it is. One linked anew needs a reset. The module leaves by itself as it is destroyed.
    Layer setGraphics(GraphicsInterface* graphics);
    // Waits for the device to finish with it; nothing for a module of another manager. Not while a frame is being drawn.
    void removeGraphics(GraphicsInterface* graphics);
    // to move, show or hide a linked one
    Layer layer(const GraphicsInterface* graphics);

    void reset(utils::Window* window);
    // The window loses its surface (a phone app goes to the background): nothing may be drawn until it is
    // there again and resetSurface is called.
    void releaseSurface();
    void resetSurface(utils::Window* window);

    VkResult checkNextFrame();
    VkResult drawFrame();
    VkResult deviceWaitIdle() const;

    std::vector<uint32_t> makeScreenshot() const;
};

} // moon::graphicsManager

#endif // GRAPHICSMANAGER_GRAPHICSMANAGER_H
