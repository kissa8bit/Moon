#include "vertices.h"

#include <cstddef>

namespace moon::models {

utils::VertexLayout SimpleVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(SimpleVertex), {
        { Format::float3, offsetof(SimpleVertex, pos) },
        { Format::float3, offsetof(SimpleVertex, normal) },
        { Format::float2, offsetof(SimpleVertex, uv0) },
    } };
}

utils::VertexLayout PBRVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(PBRVertex), {
        { Format::float3, offsetof(PBRVertex, pos) },
        { Format::float3, offsetof(PBRVertex, normal) },
        { Format::float2, offsetof(PBRVertex, uv0) },
        { Format::float2, offsetof(PBRVertex, uv1) },
        { Format::float4, offsetof(PBRVertex, tangent) },
    } };
}

utils::VertexLayout Vertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(Vertex), {
        { Format::float3, offsetof(Vertex, pos) },
        { Format::float3, offsetof(Vertex, normal) },
        { Format::float2, offsetof(Vertex, uv0) },
        { Format::float2, offsetof(Vertex, uv1) },
        { Format::float4, offsetof(Vertex, joint) },
        { Format::float4, offsetof(Vertex, weight) },
        { Format::float4, offsetof(Vertex, tangent) },
    } };
}

} // moon::models
