#include "vertexLayout.h"

#include "vkdefault.h"

namespace moon::utils {

namespace {

VkFormat toVulkan(VertexLayout::Format format) {
    switch (format) {
        case VertexLayout::Format::float2: return VK_FORMAT_R32G32_SFLOAT;
        case VertexLayout::Format::float3: return VK_FORMAT_R32G32B32_SFLOAT;
        case VertexLayout::Format::float4: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
    return VK_FORMAT_UNDEFINED;
}

}

VertexInput::VertexInput(const VertexLayout& layout) : info(vkDefault::vertexInputState()) {
    if (layout.attributes.empty()) return;

    binding = { 0, layout.stride, VK_VERTEX_INPUT_RATE_VERTEX };
    for (const auto& [format, offset] : layout.attributes) {
        attributes.push_back({ static_cast<uint32_t>(attributes.size()), 0, toVulkan(format), offset });
    }
    info.vertexBindingDescriptionCount = 1;
    info.pVertexBindingDescriptions = &binding;
    info.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
    info.pVertexAttributeDescriptions = attributes.data();
}

VertexInput::operator const VkPipelineVertexInputStateCreateInfo*() const {
    return &info;
}

} // moon::utils
