#include "pipeline.h"

#include <optional>
#include <utility>

#include "device.h"
#include "renderPass.h"
#include "vertexInput.h"

namespace moon::utils {

namespace {

VkPipelineInputAssemblyStateCreateInfo toVulkan(Topology topology) {
    auto state = vkDefault::inputAssembly();
        state.topology = topology == Topology::lines ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    return state;
}

VkCullModeFlags toVulkan(Cull cull) {
    switch (cull) {
        case Cull::none: return VK_CULL_MODE_NONE;
        case Cull::back: return VK_CULL_MODE_BACK_BIT;
        case Cull::front: return VK_CULL_MODE_FRONT_BIT;
    }
    return VK_CULL_MODE_NONE;
}

VkPipelineRasterizationStateCreateInfo toVulkan(Cull cull, const DepthBias& depthBias) {
    auto state = vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
        state.cullMode = toVulkan(cull);
        state.depthBiasEnable = depthBias.constant != 0.0f || depthBias.slope != 0.0f;
        state.depthBiasConstantFactor = depthBias.constant;
        state.depthBiasSlopeFactor = depthBias.slope;
    return state;
}

VkPipelineDepthStencilStateCreateInfo toVulkan(Depth depth, Stencil stencil) {
    auto state = depth == Depth::nearest ? vkDefault::depthStencilEnable() : vkDefault::depthStencilDisable();
    if (depth == Depth::behind) {
        state.depthTestEnable = VK_TRUE;
        state.depthCompareOp = VK_COMPARE_OP_GREATER;
    }
    if (stencil != Stencil::off) {
        // what is hidden is marked too
        const auto otherwise = stencil == Stencil::mark ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP;
        state.stencilTestEnable = VK_TRUE;
        state.back.compareOp = stencil == Stencil::mark ? VK_COMPARE_OP_ALWAYS : VK_COMPARE_OP_NOT_EQUAL;
        state.back.failOp = otherwise;
        state.back.depthFailOp = otherwise;
        state.back.passOp = VK_STENCIL_OP_REPLACE;
        state.back.compareMask = 0xff;
        state.back.writeMask = 0xff;
        state.back.reference = 1;
        state.front = state.back;
    }
    return state;
}

VkPipelineColorBlendAttachmentState toVulkan(Blend blend) {
    // the sum, of the alphas the greater one
    auto state = vkDefault::colorBlendAttachmentState(blend != Blend::replace);
    switch (blend) {
        case Blend::replace:
        case Blend::add:
            break;
        case Blend::keep:
            state.colorWriteMask = 0;
            break;
        case Blend::screen:
            state.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            break;
        case Blend::multiply:
            state.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            state.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
            state.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            state.alphaBlendOp = VK_BLEND_OP_ADD;
            break;
        case Blend::over:
            state.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            state.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            state.alphaBlendOp = VK_BLEND_OP_ADD;
            break;
    }
    return state;
}

}

Pipeline::Pipeline(const Device& device, const RenderTarget& target, const PipelineDescription& description)
    : pipelineLayout(device, description.setLayouts, description.pushConstants.size), bindPoint(VK_PIPELINE_BIND_POINT_GRAPHICS)
{
    std::vector<VkSpecializationMapEntry> constantPlaces;
    std::vector<uint32_t> constantValues;
    for (const auto& [number, value] : description.constants) {
        constantPlaces.push_back({ number, static_cast<uint32_t>(constantValues.size() * sizeof(uint32_t)), sizeof(uint32_t) });
        constantValues.push_back(value);
    }
    const VkSpecializationInfo constants{ static_cast<uint32_t>(constantPlaces.size()), constantPlaces.data(), constantValues.size() * sizeof(uint32_t), constantValues.data() };

    const auto& [folder, names] = description.shaders;
    const vkDefault::VertrxShaderModule vertexShader(device, folder / names.at(ShaderType::Vertex));
    std::vector<VkPipelineShaderStageCreateInfo> stages = { vertexShader };
    std::optional<vkDefault::FragmentShaderModule> fragmentShader;     // made in its place, it points to itself
    if (const auto name = names.find(ShaderType::Fragment); name != names.end()) {
        fragmentShader.emplace(device, folder / name->second, constants);
        stages.push_back(*fragmentShader);
    }

    const VertexInput vertexInput(description.vertexLayout);
    const auto inputAssembly = toVulkan(description.topology);
    const auto viewport = vkDefault::viewport({ 0, 0 }, target.extent);
    const auto scissor = vkDefault::scissor({ 0, 0 }, target.extent);
    const auto viewportState = vkDefault::viewportState(&viewport, &scissor);
    const auto rasterization = toVulkan(description.cull, description.depthBias);
    const auto multisample = vkDefault::multisampleState();
    const auto depthStencil = toVulkan(description.depth, description.stencil);

    std::vector<VkPipelineColorBlendAttachmentState> blends;
    for (const auto blend : description.blends) blends.push_back(toVulkan(blend));
    const auto colorBlend = vkDefault::colorBlendState(static_cast<uint32_t>(blends.size()), blends.data());

    VkGraphicsPipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        info.stageCount = static_cast<uint32_t>(stages.size());
        info.pStages = stages.data();
        info.pVertexInputState = vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewportState;
        info.pRasterizationState = &rasterization;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depthStencil;
        info.pColorBlendState = &colorBlend;
        info.layout = pipelineLayout;
        info.renderPass = *target.renderPass;
        info.subpass = target.subpass;
    pipeline = vkDefault::Pipeline(device, { info });
}

Pipeline::Pipeline(const Device& device, const PipelineDescription& description)
    : pipelineLayout(device, description.setLayouts, description.pushConstants.size), bindPoint(VK_PIPELINE_BIND_POINT_COMPUTE)
{
    const auto& [folder, names] = description.shaders;
    const vkDefault::ComputeShaderModule shader(device, folder / names.at(ShaderType::Compute));

    VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage = shader;
        info.layout = pipelineLayout;
    pipeline = vkDefault::Pipeline(device, info);
}

void Pipeline::bind(const CommandBuffer& commandBuffer) const {
    vkCmdBindPipeline(commandBuffer, bindPoint, pipeline);
}

// they are bound as they lie: a copy for each draw is not worth it
static_assert(sizeof(DescriptorSet) == sizeof(VkDescriptorSet) && std::is_standard_layout_v<DescriptorSet>);

void Pipeline::bindDescriptorSets(const CommandBuffer& commandBuffer, const DescriptorSets& descriptorSets) const {
    vkCmdBindDescriptorSets(commandBuffer, bindPoint, pipelineLayout, 0, static_cast<uint32_t>(descriptorSets.size()),
        reinterpret_cast<const VkDescriptorSet*>(descriptorSets.data()), 0, nullptr);
}

void Pipeline::pushConstants(const CommandBuffer& commandBuffer, const void* data, uint32_t size) const {
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

} // moon::utils
