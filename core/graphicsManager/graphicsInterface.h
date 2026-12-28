#ifndef MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H
#define MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H

#include <vulkan.h>

#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/semaphore.h>
#include <utils/types.h>
#include <utils/vkdefault.h>

#include <math/linearAlgebra.h>

namespace moon::graphicsManager {

struct PositionInWindow {
    math::vec2 offset{ 0.0f, 0.0f };
    math::vec2 size{ 1.0f, 1.0f };
};

class GraphicsManager;

// what the pipelines which draw into the window are made for
struct WindowTarget {
    VkExtent2D extent{ 0, 0 };
    VkFormat format{ VK_FORMAT_UNDEFINED };
    VkRenderPass renderPass{ VK_NULL_HANDLE };
};

// A module that draws into the window of a manager, see GraphicsManager::setGraphics. Its resources are on the device of
// the manager: the manager is made before the module and is destroyed after it.
//
// The manager makes a frame in two steps: all the shown modules prepare what they have, then all of them draw it in the
// window, in one pass, one over another.
class GraphicsInterface{
protected:
    // The manager the module is linked to and what the module draws with, all of it belongs to that manager. Set by the
    // manager, anew before each reset; empty while the module is not linked.
    struct Link {
        GraphicsManager* manager{ nullptr };
        const utils::PhysicalDevice* device{ nullptr };
        uint32_t resourceCount{ 0 };
        WindowTarget window;
    };

    Link link;
    PositionInWindow position;

private:
    // All the module does out of the window: it updates its data and sends its own passes to the queue, to begin after
    // waitSemaphores. Returns those to wait for before the next step; the same ones, if it has sent nothing.
    virtual utils::Semaphores prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores) = 0;
    // Only records the commands, into the pass of the window: it has begun already and is link.window.renderPass.
    virtual void drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const = 0;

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

    void setPositionInWindow(const PositionInWindow& pos) {
        position = pos;
    }

    PositionInWindow getPositionInWindow() const {
        return position;
    }
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_GRAPHICSINTERFACE_H
