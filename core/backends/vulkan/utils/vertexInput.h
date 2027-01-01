#ifndef MOON_UTILS_VERTEXINPUT_H
#define MOON_UTILS_VERTEXINPUT_H

#include <vector>

#include <vulkan.h>

#include <utils/vertexLayout.h>

namespace moon::utils {

// VertexLayout as the graphics pipeline takes it.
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

#endif // MOON_UTILS_VERTEXINPUT_H
