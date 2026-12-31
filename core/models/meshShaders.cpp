#include "meshShaders.h"

#include <filesystem>

#include <implementations/baseObject.h>
#include <interfaces/model.h>

namespace moon::models {

interfaces::ObjectShaders meshShaders(const std::string& kind, const utils::VertexLayout& vertexLayout) {
    const auto compiled = [](const std::string& name) { return (std::filesystem::path(MOON_BUILD_PATH) / "spv/models" / name).string(); };

    interfaces::ObjectShaders shaders;
        shaders.drawing = {
            { utils::ShaderType::Vertex, compiled("base/base" + kind + "Vert.spv") },
            { utils::ShaderType::Fragment, compiled("base/baseFrag.spv") }
        };
        shaders.shadow = { { utils::ShaderType::Vertex, compiled("shadow/shadowMap" + kind + "Vert.spv") } };
        shaders.outlining = {
            { utils::ShaderType::Vertex, compiled("outlining/outlining" + kind + "Vert.spv") },
            { utils::ShaderType::Fragment, compiled("outlining/outliningFrag.spv") }
        };
        shaders.shadowOfFrontSides = true;
        shaders.objectBindings = {                      // set in the G-buffer pass, one less in the shadow one
            implementations::BaseObject::bindings(),    // 2
            interfaces::InstanceData::bindings()        // 3
        };
        shaders.pushConstantSize = sizeof(interfaces::Primitive::Constants);
        shaders.vertexLayout = vertexLayout;
    return shaders;
}

} // moon::models
