#include "workflow.h"

namespace moon::interfaces {

Workflow& Workflow::setDeviceProp(VkPhysicalDevice physical, VkDevice logical){
    physicalDevice = physical;
    device = logical;
    return *this;
}

std::string fullscreenShader() {
    return (std::filesystem::path(MOON_BUILD_PATH) / "spv/shaders/fullscreen/fullscreenVert.spv").string();
}

} // moon::interfaces
