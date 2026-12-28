#include <chrono>
#include <utility>
#include <filesystem>

#include <graphicsManager/graphicsManager.h>
#include <utils/memory.h>

#include "glfwWindow.h"

#if defined(TESTCUDA)
    #include "testCuda.h"
#else
    #error "No test scene defined. Use sceneEditor target or define TESTCUDA."
#endif

VkPhysicalDeviceFeatures physicalDeviceFeatures(){
    VkPhysicalDeviceFeatures deviceFeatures{};
    deviceFeatures.samplerAnisotropy = VK_TRUE;
    deviceFeatures.independentBlend = VK_TRUE;
    deviceFeatures.sampleRateShading = VK_TRUE;
    deviceFeatures.imageCubeArray = VK_TRUE;
    deviceFeatures.fragmentStoresAndAtomics = VK_TRUE;
    deviceFeatures.fillModeNonSolid = VK_TRUE;
    return deviceFeatures;
}

std::pair<uint32_t, uint32_t> resize(moon::tests::GlfwWindow& window, moon::graphicsManager::GraphicsManager& app, scene& testScene) {
    window.resize();
    app.reset((moon::utils::Window*)&window);
    testScene.resize();
    return { window.sizes()[0], window.sizes()[1] };
}

using clk = std::chrono::high_resolution_clock;
template<typename type>
type period(clk::time_point time){
    return std::chrono::duration<type, std::chrono::seconds::period>(clk::now() - time).count();
}

int main()
{
    uint32_t WIDTH = 1024;
    uint32_t HEIGHT = 720;
    uint32_t resCount = 2;
    uint32_t imageCount = 3;

    const std::filesystem::path ExternalPath = ROOT_PATH;

    moon::tests::GlfwWindow window({WIDTH, HEIGHT}, ExternalPath / "dependences/texture/icon.PNG");

    moon::graphicsManager::GraphicsManager app((moon::utils::Window*)&window, imageCount, resCount, physicalDeviceFeatures());

#if defined(TESTCUDA)
    testCuda testScene(app, window, ExternalPath);
#endif

#ifndef DEBUG_PRINT_DISABLE
    moon::utils::Memory::instance().status();
#endif

    for(float time = 1.0f; !window.isClosed();){
        const auto start = clk::now();
        if (app.checkNextFrame().outdated()) {
            std::tie(WIDTH, HEIGHT) = resize(window, app, testScene);
            continue;
        }

        testScene.updateFrame(app.getResourceIndex().get(), time);

        if (app.drawFrame().outdated() || window.windowResized()) {
            std::tie(WIDTH, HEIGHT) = resize(window, app, testScene);
        }
        time = period<float>(start);
    }

    app.deviceWaitIdle();

    return 0;
}
