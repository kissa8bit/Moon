#ifndef GRAPHICSMANAGER_GRAPHICSMANAGER_H
#define GRAPHICSMANAGER_GRAPHICSMANAGER_H

#include <utils/commandPool.h>
#include <utils/instance.h>
#include <utils/device.h>
#include <utils/swapChain.h>
#include <utils/fence.h>
#include <utils/semaphore.h>
#include <utils/result.h>
#include <utils/types.h>

#include "graphicsInterface.h"
#include "graphicsLayers.h"
#include "windowPass.h"

namespace moon::graphicsManager {

class GraphicsManager
{
private:
    utils::Instance                 instance;
    utils::PhysicalDevice           device;
    utils::SwapChain                swapChain;

    GraphicsLayers                  layers;
    WindowPass                      windowPass;

    utils::CommandPool              commandPool;
    utils::CommandBuffers           commandBuffers;     // the pass of the window

    utils::Semaphores               imageAvailable;     // the GPU waits for the image of the window
    utils::Semaphores               imageDrawn;         // the window waits for its image, by the number of the image
    utils::Fences                   frameFinished;      // the CPU waits for the frame

    utils::ImageIndex imageIndex{0};
    uint32_t imageCount{0};     // asked for; the swapchain says how many there are
    utils::ResourceIndex resourceIndex{0};
    uint32_t resourceCount{0};

    void attach(GraphicsInterface* graphics);

public:
    // As imageCount: as many swapchain images as the surface suits best (see utils::SwapChain::reset).
    static constexpr uint32_t autoImageCount = utils::SwapChain::autoImageCount;

    GraphicsManager(utils::Window* window, uint32_t imageCount = autoImageCount, uint32_t resourceCount = 1, const utils::DeviceFeatures& features = {});
    // the modules keep its address
    GraphicsManager(const GraphicsManager&) = delete;
    GraphicsManager& operator=(const GraphicsManager&) = delete;
    ~GraphicsManager();

    const utils::Instance&  getInstance() const;
    const utils::SwapChain& getSwapChain() const;
    utils::ResourceIndex    getResourceIndex() const;
    uint32_t                getResourceCount() const;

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
    // there again and reset is called.
    void releaseSurface();

    // A frame: the image of the window to draw in, then the drawing itself. If the window is outdated, reset is to be called,
    // and there is no frame to draw after such a check. Any other failure throws.
    utils::WindowResult checkNextFrame();
    utils::WindowResult drawFrame();
    void deviceWaitIdle() const;

    std::vector<uint32_t> makeScreenshot() const;
};

} // moon::graphicsManager

#endif // GRAPHICSMANAGER_GRAPHICSMANAGER_H
