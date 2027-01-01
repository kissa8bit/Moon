#include "lightShaders.h"

#include <filesystem>

namespace moon::implementations {

interfaces::LightShaders lightShaders(const std::string& vertex, const std::string& fragment, std::vector<interfaces::Scattering> scatterings) {
    const auto compiled = [](const std::string& name) { return (std::filesystem::path(MOON_BUILD_PATH) / "spv/implementations/deferred" / name).string(); };

    interfaces::LightShaders shaders;
        shaders.drawing = {
            { utils::ShaderType::Vertex, compiled(vertex + "Vert.spv") },
            { utils::ShaderType::Fragment, compiled(fragment + "Frag.spv") }
        };
        shaders.scatterings = std::move(scatterings);
    return shaders;
}

} // moon::implementations
