#include "pipeline.h"

#include <utility>

#include "renderPass.h"

namespace moon::utils {

namespace {

VkPipelineRasterizationStateCreateInfo toVulkan(Cull cull) {
    auto state = vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
        state.cullMode = cull == Cull::back ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    return state;
}

VkPipelineColorBlendAttachmentState toVulkan(Blend blend) {
    auto state = vkDefault::colorBlendAttachmentState(blend != Blend::replace);
    if (blend == Blend::over) {
        state.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        state.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        state.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    return state;
}

}

Pipeline::Pipeline(VkDevice device, const RenderTarget& target, const PipelineDescription& description)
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
    const vkDefault::FragmentShaderModule fragmentShader(device, folder / names.at(ShaderType::Fragment), constants);
    const std::vector<VkPipelineShaderStageCreateInfo> stages = { vertexShader, fragmentShader };

    const VertexInput vertexInput(description.vertexLayout);
    const auto inputAssembly = vkDefault::inputAssembly();
    const auto viewport = vkDefault::viewport({ 0, 0 }, target.extent);
    const auto scissor = vkDefault::scissor({ 0, 0 }, target.extent);
    const auto viewportState = vkDefault::viewportState(&viewport, &scissor);
    const auto rasterization = toVulkan(description.cull);
    const auto multisample = vkDefault::multisampleState();
    const auto depthStencil = vkDefault::depthStencilDisable();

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
    pipeline = vkDefault::Pipeline(device, { info });
}

Pipeline::Pipeline(VkDevice device, const PipelineDescription& description)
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

Pipeline::Pipeline(VkDevice device, vkDefault::PipelineLayout&& pipelineLayout, const std::vector<VkGraphicsPipelineCreateInfo>& info)
    : pipelineLayout(std::move(pipelineLayout)), pipeline(device, info), bindPoint(VK_PIPELINE_BIND_POINT_GRAPHICS)
{}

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
