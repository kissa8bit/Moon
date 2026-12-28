#include "graphicsManager.h"

#include <utils/operations.h>

#include <iostream>
#include <string>

namespace moon::graphicsManager {

GraphicsManager::GraphicsManager(utils::Window* window, uint32_t imageCount, uint32_t resourceCount, const VkPhysicalDeviceFeatures& deviceFeatures) :
    instance(window),
    device(utils::PhysicalDevice::choose(instance, deviceFeatures)),
    imageCount(imageCount),
    resourceCount(resourceCount) {
    CHECK_M(resourceCount > 0, "[ GraphicsManager::GraphicsManager ] resourceCount must be greater than 0");
    reset(window);
}

GraphicsManager::~GraphicsManager() {
    deviceWaitIdle();
    for (const auto& [graphics, shown] : layers) {
        // the checks throw, a destructor must not
        std::cerr << "[ GraphicsManager::~GraphicsManager ] a linked graphics outlives its manager" << std::endl;
        graphics->link = {};
    }
}

void GraphicsManager::reset(utils::Window* window){
    deviceWaitIdle();

    CHECK(swapChain.reset(instance, &device, window, imageCount));
    windowPass = WindowPass(device.device(), swapChain);

    imageAvailable.clear();
    frameFinished.clear();
    for (uint32_t i = 0; i < resourceCount; i++) {
        imageAvailable.emplace_back(device.device());
        frameFinished.emplace_back(device.device());
    }

    // the pass of the window is a new one
    for (const auto& [graphics, shown] : layers) {
        attach(graphics);
        graphics->reset();
    }
}

void GraphicsManager::releaseSurface() {
    deviceWaitIdle();
    swapChain.release();
}

void GraphicsManager::attach(GraphicsInterface* graphics) {
    const auto info = swapChain.info();
    graphics->link = { this, &device, resourceCount, { info.Extent, info.Format, windowPass.getRenderPass() } };
}

Layer GraphicsManager::setGraphics(GraphicsInterface* graphics){
    if (graphics->link.manager != this) {
        graphics->detach();
        attach(graphics);
    }
    return layers.add(graphics);
}

void GraphicsManager::removeGraphics(GraphicsInterface* graphics) {
    if (graphics->link.manager != this) return;
    deviceWaitIdle();
    layers.remove(graphics);
    graphics->link = {};
}

Layer GraphicsManager::layer(const GraphicsInterface* graphics) {
    return layers.layer(graphics);
}

VkResult GraphicsManager::checkNextFrame(){
    frameFinished.at(resourceIndex.get()).wait();

    VkResult acquireResult = swapChain.acquireNextImage(imageAvailable.at(resourceIndex.get()), imageIndex);
    if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR) {
        return acquireResult;
    } else if (acquireResult != VK_SUCCESS && acquireResult != VK_SUBOPTIMAL_KHR) {
        return CHECK(acquireResult);
    }

    frameFinished.at(resourceIndex.get()).reset();
    return acquireResult;
}

VkResult GraphicsManager::drawFrame(){
    utils::vkDefault::VkSemaphores semaphores = { imageAvailable.at(resourceIndex.get()) };
    for (const auto& [graphics, shown] : layers) {
        if (shown) {
            semaphores = graphics->prepare(resourceIndex, semaphores);
        }
    }

    const VkSemaphore windowSemaphore = windowPass.draw(imageIndex, semaphores, frameFinished.at(resourceIndex.get()), device.device()(0,0),
        [this](VkCommandBuffer commandBuffer) {
            for (const auto& [graphics, shown] : layers) {
                if (shown) {
                    graphics->drawInWindow(resourceIndex, commandBuffer);
                }
            }
        });

    resourceIndex = utils::ResourceIndex((resourceIndex.get() + 1) % resourceCount);

    return swapChain.present(windowSemaphore, imageIndex);
}

VkResult GraphicsManager::deviceWaitIdle() const {
    return device.device().waitIdle();
}

const utils::Instance&  GraphicsManager::getInstance()      const {return instance;}
const utils::SwapChain& GraphicsManager::getSwapChain()     const {return swapChain;}
utils::ResourceIndex    GraphicsManager::getResourceIndex() const {return resourceIndex;}
uint32_t                GraphicsManager::getResourceCount() const {return resourceCount;}

std::vector<uint32_t> GraphicsManager::makeScreenshot() const {
    return swapChain.makeScreenshot(imageIndex);
}

} // moon::graphicsManager
