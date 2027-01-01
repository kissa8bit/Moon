#include "workflow.h"

namespace moon::interfaces {

std::string fullscreenShader() {
    return (std::filesystem::path(MOON_BUILD_PATH) / "spv/shaders/fullscreen/fullscreenVert.spv").string();
}

} // moon::interfaces
