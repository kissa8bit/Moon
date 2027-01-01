#include "graphicsManager.h"

#include <utils/operations.h>

#include <iostream>
#include <string>

namespace moon::graphicsManager {

GraphicsManager::GraphicsManager(utils::Window* window, uint32_t imageCount, uint32_t resourceCount, const utils::DeviceFeatures& features) :
    instance(window),
    device(utils::PhysicalDevice::choose(instance, features)),
    imageCount(imageCount),
    resourceCount(resourceCount) {
    CHECK_M(resourceCount > 0, "[ GraphicsManager::GraphicsManager ] resourceCount must be greater than 0");
    reset(window);
}

GraphicsManager::~GraphicsManager() {
    (void)device.device().waitIdle();   // the check throws, a destructor must not
    for (const auto& [graphics, shown] : layers) {
        std::cerr << "[ GraphicsManager::~GraphicsManager ] a linked graphics outlives its manager" << std::endl;
        graphics->link = {};
    }
}

void GraphicsManager::reset(utils::Window* window){
    deviceWaitIdle();

    swapChain.reset(instance, &device, window, imageCount);
    windowPass = WindowPass(device.device(), swapChain);

    commandPool = utils::CommandPool(device.device(), resourceCount);
    commandBuffers = commandPool.allocate();

    imageDrawn.clear();
    for (uint32_t i = 0; i < swapChain.info().count; i++) {
        imageDrawn.emplace_back(device.device());
    }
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
    graphics->link = { this, &device, resourceCount, windowPass.getTarget() };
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
    (void)device.device().waitIdle();   // unchecked: the destructors of the modules come here
    layers.remove(graphics);
    graphics->link = {};
}

Layer GraphicsManager::layer(const GraphicsInterface* graphics) {
    return layers.layer(graphics);
}

utils::WindowResult GraphicsManager::checkNextFrame(){
    frameFinished.at(resourceIndex.get()).wait();

    const auto result = swapChain.acquireNextImage(imageAvailable.at(resourceIndex.get()), imageIndex);
    result.check();
    if (!result.outdated()) {
        frameFinished.at(resourceIndex.get()).reset();
    }
    return result;
}

utils::WindowResult GraphicsManager::drawFrame(){
    utils::Semaphores semaphores = { imageAvailable.at(resourceIndex.get()) };
    for (const auto& [graphics, shown] : layers) {
        if (shown) {
            semaphores = graphics->prepare(resourceIndex, semaphores);
        }
    }

    const auto& commandBuffer = commandBuffers[resourceIndex];
    commandBuffer.beginOnce();
    windowPass.begin(commandBuffer, imageIndex);
    for (const auto& [graphics, shown] : layers) {
        if (shown) {
            graphics->drawInWindow(commandBuffer);
        }
    }
    windowPass.end(commandBuffer);
    commandBuffer.end();

    const auto& drawn = imageDrawn.at(imageIndex.get());
    device.device()(0,0).submit({ .commandBuffers = { commandBuffer }, .wait = semaphores, .signal = { drawn } }, frameFinished.at(resourceIndex.get()));

    resourceIndex = utils::ResourceIndex((resourceIndex.get() + 1) % resourceCount);

    const auto result = swapChain.present(drawn, imageIndex);
    result.check();
    return result;
}

void GraphicsManager::deviceWaitIdle() const {
    device.device().waitIdle().check();
}

const utils::Instance&  GraphicsManager::getInstance()      const {return instance;}
const utils::SwapChain& GraphicsManager::getSwapChain()     const {return swapChain;}
utils::ResourceIndex    GraphicsManager::getResourceIndex() const {return resourceIndex;}
uint32_t                GraphicsManager::getResourceCount() const {return resourceCount;}

std::vector<uint32_t> GraphicsManager::makeScreenshot() const {
    return swapChain.makeScreenshot(imageIndex);
}

} // moon::graphicsManager
