#ifndef MOON_MODELS_VERTICES_H
#define MOON_MODELS_VERTICES_H

#include <cstdint>
#include <vector>

#include <math/linearAlgebra.h>

#include <utils/vertexLayout.h>

namespace moon::models {

using Indices = std::vector<uint32_t>;

struct PlyVertex {
    alignas(16) math::vec3 pos{ 0.0f };
    alignas(16) math::vec3 normal{ 0.0f };
    alignas(8)  math::vec2 uv0{ 0.0f };

    static utils::VertexLayout layout();
};

using PlyVertices = std::vector<PlyVertex>;

struct GltfVertex {
    alignas(16) math::vec3 pos{ 0.0f };
    alignas(16) math::vec3 normal{ 0.0f };
    alignas(8)  math::vec2 uv0{ 0.0f };
    alignas(8)  math::vec2 uv1{ 0.0f };
    alignas(16) math::vec4 tangent{ 0.0f, 0.0f, 0.0f, 1.0f };

    static utils::VertexLayout layout();
};

using GltfVertices = std::vector<GltfVertex>;

struct GltfAnimVertex {
    alignas(16) math::vec3 pos{ 0.0f };
    alignas(16) math::vec3 normal{ 0.0f };
    alignas(8)  math::vec2 uv0{ 0.0f };
    alignas(8)  math::vec2 uv1{ 0.0f };
    alignas(16) math::vec4 joint{ -1.0f };
    alignas(16) math::vec4 weight{ 1.0f, 0.0f, 0.0f, 0.0f };
    alignas(16) math::vec4 tangent{ 0.0f, 0.0f, 0.0f, 1.0f };

    static utils::VertexLayout layout();
};

using GltfAnimVertices = std::vector<GltfAnimVertex>;

} // moon::models

#endif // MOON_MODELS_VERTICES_H
