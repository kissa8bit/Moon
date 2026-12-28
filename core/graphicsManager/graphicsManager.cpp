#include "graphicsManager.h"

#include <iostream>
#include <string>

namespace moon::graphicsManager {

GraphicsManager::GraphicsManager(utils::Window* window, uint32_t imageCount, uint32_t resourceCount, const VkPhysicalDeviceFeatures& deviceFeatures) :
    imageCount(imageCount),
    resourceCount(resourceCount) {
    CHECK_M(resourceCount > 0, "[ GraphicsManager::GraphicsManager ] resourceCount must be greater than 0");
    createInstance(window);
    createDevice(deviceFeatures);
    createSurface(window);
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
    createSwapChain(window);
    createWindowPass();
    createSyncObjects();

    // the pass of the window is a new one
    for (const auto& [graphics, shown] : layers) {
        attach(graphics);
        graphics->reset();
    }
}

void GraphicsManager::releaseSurface() {
    deviceWaitIdle();
    swapChainKHR.release();
    surface = utils::vkDefault::Surface();
}

void GraphicsManager::resetSurface(utils::Window* window) {
    createSurface(window);
    reset(window);
}

void GraphicsManager::createInstance(utils::Window* window){
    VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Moon Graphics Manager";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "No Engine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_0;

    std::vector<const char*> extensions;
    if(window){
        extensions = window->getExtensions();
    }

    bool enableValidationLayers = moon::utils::validationLayer::checkSupport(validationLayers);
    if(enableValidationLayers){
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
        debugCreateInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debugCreateInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debugCreateInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debugCreateInfo.pfnUserCallback = moon::utils::validationLayer::debugCallback;
    VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;
        createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        createInfo.ppEnabledExtensionNames = extensions.data();
        createInfo.enabledLayerCount = enableValidationLayers ? static_cast<uint32_t>(validationLayers.size()) : 0;
        createInfo.ppEnabledLayerNames = enableValidationLayers ? validationLayers.data() : nullptr;
        createInfo.pNext = enableValidationLayers ? (VkDebugUtilsMessengerCreateInfoEXT*) &debugCreateInfo : nullptr;

    instance = utils::vkDefault::Instance(createInfo);

    if (enableValidationLayers) {
        debugMessenger = utils::vkDefault::DebugUtilsMessenger(instance);
    }
}

void GraphicsManager::createDevice(const VkPhysicalDeviceFeatures& deviceFeatures){
    CHECK_M(instance, "[ GraphicsManager::createDevice ] instance is VK_NULL_HANDLE");

    uint32_t deviceCount = 0;
    CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr));

    std::vector<VkPhysicalDevice> phDevices(deviceCount);
    CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, phDevices.data()));

    // the first discrete one, or the first of all if there is none
    const auto isDiscrete = [](const moon::utils::PhysicalDevice& physicalDevice) {
        return physicalDevice.properties().type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    };
    for (const auto phDevice : phDevices){
        auto candidate = moon::utils::PhysicalDevice(phDevice, deviceFeatures, deviceExtensions);
        if (!device || (!isDiscrete(device) && isDiscrete(candidate))) {
            device = std::move(candidate);
        }
    }

    CHECK_M(device != VK_NULL_HANDLE, "[ GraphicsManager::createDevice ] no suitable device found");
    CHECK(device.createDevice({ {0, 2} }));
}

void GraphicsManager::createSurface(utils::Window* window){
    CHECK_M(instance, "[ GraphicsManager::createSurface ] instance is VK_NULL_HANDLE");
    CHECK_M(window, "[ GraphicsManager::createSurface ] Window is nullptr");

    surface = utils::vkDefault::Surface(instance, window);
    CHECK_M(device.presentSupport(surface), "[ GraphicsManager::createSurface ] device doesn't support present");
}

void GraphicsManager::createSwapChain(utils::Window* window){
    CHECK_M(window, "[ GraphicsManager::createSwapChain ] Window is nullptr");
    CHECK_M(surface, "[ GraphicsManager::createSwapChain ] surface is VK_NULL_HANDLE");
    CHECK(swapChainKHR.reset(&device, window, surface, imageCount));
}

void GraphicsManager::createWindowPass(){
    windowPass = WindowPass(device.device(), swapChainKHR);
}

void GraphicsManager::attach(GraphicsInterface* graphics) {
    const auto info = swapChainKHR.info();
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

void GraphicsManager::createSyncObjects(){
    availableSemaphores.resize(resourceCount);
    for (auto& semaphore : availableSemaphores) {
        semaphore = utils::vkDefault::Semaphore(device.device());
    }

    fences.resize(resourceCount);
    for (auto& fence : fences) {
        fence = utils::vkDefault::Fence(device.device());
    }
}

VkResult GraphicsManager::checkNextFrame(){
    if (auto result = CHECK(vkWaitForFences(device.device(), 1, fences.at(resourceIndex.get()), VK_TRUE, UINT64_MAX)); result)
        return result;

    VkResult acquireResult = swapChainKHR.acquireNextImage(availableSemaphores.at(resourceIndex.get()), imageIndex);
    if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR) {
        return acquireResult;
    } else if (acquireResult != VK_SUCCESS && acquireResult != VK_SUBOPTIMAL_KHR) {
        return CHECK(acquireResult);
    }

    CHECK(vkResetFences(device.device(), 1, fences.at(resourceIndex.get())));
    return acquireResult;
}

VkResult GraphicsManager::drawFrame(){
    utils::vkDefault::VkSemaphores semaphores = { availableSemaphores.at(resourceIndex.get()) };
    for (const auto& [graphics, shown] : layers) {
        if (shown) {
            semaphores = graphics->prepare(resourceIndex, semaphores);
        }
    }

    const VkSemaphore windowSemaphore = windowPass.draw(imageIndex, semaphores, fences.at(resourceIndex.get()), device.device()(0,0),
        [this](VkCommandBuffer commandBuffer) {
            for (const auto& [graphics, shown] : layers) {
                if (shown) {
                    graphics->drawInWindow(resourceIndex, commandBuffer);
                }
            }
        });

    resourceIndex = utils::ResourceIndex((resourceIndex.get() + 1) % resourceCount);

    return swapChainKHR.present(windowSemaphore, imageIndex);
}

VkResult GraphicsManager::deviceWaitIdle() const {
    return vkDeviceWaitIdle(device.device());
}

VkInstance              GraphicsManager::getInstance()      const {return instance;}
VkExtent2D              GraphicsManager::getImageExtent()   const {return swapChainKHR.info().Extent;}
utils::ResourceIndex    GraphicsManager::getResourceIndex() const {return resourceIndex;}
uint32_t                GraphicsManager::getResourceCount() const {return resourceCount;}
uint32_t                GraphicsManager::getImageCount()    const {return swapChainKHR.info().Count;}

std::vector<uint32_t> GraphicsManager::makeScreenshot() const {
    return swapChainKHR.makeScreenshot(imageIndex);
}

} // moon::graphicsManager
