#ifndef MOON_UTILS_VERTEXLAYOUT_H
#define MOON_UTILS_VERTEXLAYOUT_H

#include <cstdint>
#include <vector>

namespace moon::utils {

// How the vertices lie in their buffer.
struct VertexLayout {
    enum class Format {
        float2,
        float3,
        float4
    };

    struct Attribute {
        Format format;
        uint32_t offset;    // in the vertex, bytes
    };

    uint32_t stride{ 0 };                   // from a vertex to the next one, bytes
    std::vector<Attribute> attributes{};    // by the locations of the vertex shader, none - it makes the vertices by their numbers
};

} // moon::utils

#endif // MOON_UTILS_VERTEXLAYOUT_H
