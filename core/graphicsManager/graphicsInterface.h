#ifndef MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H
#define MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H

#include <vector>
#include <memory>

#include <vulkan.h>

#include <utils/device.h>
#include <utils/swapChain.h>

#include <math/linearAlgebra.h>

namespace moon::graphicsManager {

struct PositionInWindow {
    math::vec2 offset{ 0.0f, 0.0f };
    math::vec2 size{ 1.0f, 1.0f };
};

class GraphicsManager;

// A module that draws into the window of a manager, see GraphicsManager::setGraphics. Its resources are on the device of
// the manager: the manager is made before the module and is destroyed after it.
class GraphicsInterface{
protected:
    // The manager the module is linked to and what the module draws with, all of it belongs to that manager. Set by the
    // manager, anew before each reset; empty while the module is not linked.
    struct Link {
        GraphicsManager* manager{ nullptr };
        const utils::PhysicalDevice* device{ nullptr };
        const utils::SwapChain* swapChain{ nullptr };
        uint32_t resourceCount{ 0 };
        VkRenderPass renderPass{ VK_NULL_HANDLE };
    };

    Link link;
    PositionInWindow position;

private:
    virtual void update(utils::ResourceIndex resourceIndex) = 0;
    virtual utils::vkDefault::VkSemaphores submit(utils::ResourceIndex resourceIndex, const utils::vkDefault::VkSemaphores& externalSemaphore) = 0;
    virtual void draw(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) const = 0;

    friend class GraphicsLinker;
    friend class GraphicsManager;

public:
    GraphicsInterface() = default;
    // the manager keeps its address
    GraphicsInterface(const GraphicsInterface&) = delete;
    GraphicsInterface& operator=(const GraphicsInterface&) = delete;
    // It leaves its manager, but the resources of the heir are gone by then: the heir calls detach() first of all in
    // a destructor of its own, so that the device does not use them any more. So does the owner of the objects bound to
    // the module, if they are destroyed before it.
    virtual ~GraphicsInterface();

    // Leaves the manager as soon as the device has finished with the module; not while a frame is being drawn.
    void detach();
    bool isAttached() const { return link.manager != nullptr; }

    virtual void reset() = 0;

    virtual void setPositionInWindow(const PositionInWindow& pos) {
        position = pos;
    }

    virtual PositionInWindow getPositionInWindow() const {
        return position;
    }
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H
