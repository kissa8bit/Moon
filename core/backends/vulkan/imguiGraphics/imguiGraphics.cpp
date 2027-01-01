#include "imguiGraphics.h"

#include "imgui.h"
#include "imgui_impl_vulkan.h"

#include <graphicsManager/graphicsManager.h>

#include <utils/operations.h>

namespace moon::imguiGraphics {

ImguiGraphics::ImguiGraphics() {
    setupImguiContext();
}

ImguiGraphics::~ImguiGraphics(){
    detach();
    if (isImGuilVulkanInit) {
        ImGui_ImplVulkan_Shutdown();
    }
    ImGui::DestroyContext();
}

void ImguiGraphics::setupImguiContext(){
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
}

void ImguiGraphics::reset() {
    if (isImGuilVulkanInit) {
        ImGui_ImplVulkan_Shutdown();
    }

    std::vector<VkDescriptorPoolSize> descriptorPoolSize = { VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 } };
    VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = static_cast<uint32_t>(descriptorPoolSize.size());
        poolInfo.pPoolSizes = descriptorPoolSize.data();
    descriptorPool = utils::vkDefault::DescriptorPool(link.device->device(), poolInfo);

    ImGui_ImplVulkan_InitInfo initInfo = {};
        initInfo.Instance = link.manager->getInstance();
        initInfo.PhysicalDevice = *link.device;
        initInfo.Device = link.device->device();
        initInfo.QueueFamily = 0;
        initInfo.Queue = link.device->device()(0,0);
        initInfo.PipelineCache = VK_NULL_HANDLE;
        initInfo.DescriptorPool = descriptorPool;
        initInfo.Subpass = 0;
        initInfo.MinImageCount = link.manager->getSwapChain().info().count;
        initInfo.ImageCount = link.manager->getSwapChain().info().count;
        initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        initInfo.Allocator = VK_NULL_HANDLE;
        initInfo.CheckVkResultFn = [](VkResult result){moon::utils::debug::checkResult(result,"");};
        initInfo.RenderPass = *link.window.renderPass;
    ImGui_ImplVulkan_Init(&initInfo);

    updateFonts();
	isImGuilVulkanInit = true;
}

void ImguiGraphics::newFrame() const {
    ImGui_ImplVulkan_NewFrame();
}

void ImguiGraphics::updateFonts() const {
    CHECK_M(ImGui_ImplVulkan_CreateFontsTexture(), "[ ImguiGraphics::updateFonts ] the fonts are not on the device");
}

utils::Semaphores ImguiGraphics::prepare(utils::ResourceIndex, const utils::Semaphores& waitSemaphores) {
    return waitSemaphores;
}

void ImguiGraphics::drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const {
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);
}

} // moon::imguiGraphics
