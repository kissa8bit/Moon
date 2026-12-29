#include "objectShaders.h"

namespace moon::interfaces {

VkPipelineVertexInputStateCreateInfo ObjectShaders::vertexInput() const {
    VkPipelineVertexInputStateCreateInfo info = utils::vkDefault::vertexInputState();
        info.vertexBindingDescriptionCount = static_cast<uint32_t>(vertexBindings.size());
        info.pVertexBindingDescriptions = vertexBindings.data();
        info.vertexAttributeDescriptionCount = static_cast<uint32_t>(vertexAttributes.size());
        info.pVertexAttributeDescriptions = vertexAttributes.data();
    return info;
}

utils::vkDefault::PipelineLayout ObjectShaders::createPipelineLayout(VkDevice device, std::vector<VkDescriptorSetLayout> passLayouts) const {
    // needed only while the pipeline layout is created
    std::vector<utils::vkDefault::DescriptorSetLayout> layouts;
    for (const auto& createLayout : objectLayouts) {
        passLayouts.push_back(layouts.emplace_back(createLayout(device)));
    }
    std::vector<VkPushConstantRange> pushConstantRanges;
    if (pushConstantSize > 0) {
        pushConstantRanges.push_back(VkPushConstantRange{ VK_SHADER_STAGE_ALL, 0, pushConstantSize });
    }
    return utils::vkDefault::PipelineLayout(device, passLayouts, pushConstantRanges);
}

const utils::Pipeline* ObjectPipelines::find(const Object& object) const {
    if (const auto* shaders = object.shaders()) {
        const auto found = customs.find(shaders);
        return found != customs.end() ? &found->second : nullptr;
    }
    const auto found = types.find(object.objectMask().type());
    return found != types.end() ? &found->second : nullptr;
}

} // moon::interfaces
