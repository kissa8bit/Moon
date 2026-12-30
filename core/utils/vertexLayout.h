#ifndef MOON_UTILS_VERTEXLAYOUT_H
#define MOON_UTILS_VERTEXLAYOUT_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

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

// The same as the graphics pipeline takes it.
class VertexInput {
private:
    VkVertexInputBindingDescription binding{};
    std::vector<VkVertexInputAttributeDescription> attributes;
    VkPipelineVertexInputStateCreateInfo info{};

public:
    explicit VertexInput(const VertexLayout& layout);
    VertexInput(const VertexInput&) = delete;       // the info points to the members
    VertexInput& operator=(const VertexInput&) = delete;

    operator const VkPipelineVertexInputStateCreateInfo*() const;
};

} // moon::utils

#endif // MOON_UTILS_VERTEXLAYOUT_H
