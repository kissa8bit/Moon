#include "vertices.h"

#include <cstddef>

namespace moon::models {

utils::VertexLayout PlyVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(PlyVertex), {
        { Format::float3, offsetof(PlyVertex, pos) },
        { Format::float3, offsetof(PlyVertex, normal) },
        { Format::float2, offsetof(PlyVertex, uv0) },
    } };
}

utils::VertexLayout GltfVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(GltfVertex), {
        { Format::float3, offsetof(GltfVertex, pos) },
        { Format::float3, offsetof(GltfVertex, normal) },
        { Format::float2, offsetof(GltfVertex, uv0) },
        { Format::float2, offsetof(GltfVertex, uv1) },
        { Format::float4, offsetof(GltfVertex, tangent) },
    } };
}

utils::VertexLayout GltfAnimVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(GltfAnimVertex), {
        { Format::float3, offsetof(GltfAnimVertex, pos) },
        { Format::float3, offsetof(GltfAnimVertex, normal) },
        { Format::float2, offsetof(GltfAnimVertex, uv0) },
        { Format::float2, offsetof(GltfAnimVertex, uv1) },
        { Format::float4, offsetof(GltfAnimVertex, joint) },
        { Format::float4, offsetof(GltfAnimVertex, weight) },
        { Format::float4, offsetof(GltfAnimVertex, tangent) },
    } };
}

} // moon::models
