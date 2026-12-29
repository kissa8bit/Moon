#include "graphics.h"

#include <utils/operations.h>
#include <interfaces/camera.h>

namespace moon::deferredGraphics {

struct LightPassPushConst{
    alignas(4) float minAmbientFactor;
};

Graphics::AmbientLighting::AmbientLighting(const Lighting& parent) : parent(parent) {}

void Graphics::AmbientLighting::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass){
    const VkBool32 separateAir = parent.separateAir();
    const VkSpecializationMapEntry specializationMapEntry{ 1, 0, sizeof(separateAir) };
    const VkSpecializationInfo specializationInfo{ 1, &specializationMapEntry, sizeof(separateAir), &separateAir };

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parent.parameters.shadersPath / shadersNames.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parent.parameters.shadersPath / shadersNames.at(utils::ShaderType::Fragment), specializationInfo);
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parent.parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parent.parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    VkPipelineColorBlendAttachmentState colorBlendAttachment = utils::vkDefault::colorBlendAttachmentState(VK_TRUE);
        colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;

    // the air dims what the geometry has emitted
    VkPipelineColorBlendAttachmentState bloomBlendAttachment = utils::vkDefault::colorBlendAttachmentState(VK_TRUE);
        bloomBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        bloomBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        bloomBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        bloomBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;

    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachments = {
        colorBlendAttachment,
        bloomBlendAttachment
    };
    if (separateAir) colorBlendAttachments.push_back(colorBlendAttachment);
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachments.size()), colorBlendAttachments.data());

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_ALL;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(LightPassPushConst);
    std::vector<VkDescriptorSetLayout> descriptorSetLayout = {parent.cameraDescriptorSetLayout, parent.descriptorSets.layout(), parent.mediumDescriptorSetLayout};
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayout, pushConstantRange);

    std::vector<VkGraphicsPipelineCreateInfo> pipelineInfo;
    pipelineInfo.push_back(VkGraphicsPipelineCreateInfo{});
        pipelineInfo.back().sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.back().pNext = nullptr;
        pipelineInfo.back().stageCount = static_cast<uint32_t>(shaderStages.size());
        pipelineInfo.back().pStages = shaderStages.data();
        pipelineInfo.back().pVertexInputState = &vertexInputInfo;
        pipelineInfo.back().pInputAssemblyState = &inputAssembly;
        pipelineInfo.back().pViewportState = &viewportState;
        pipelineInfo.back().pRasterizationState = &rasterizer;
        pipelineInfo.back().pMultisampleState = &multisampling;
        pipelineInfo.back().pColorBlendState = &colorBlending;
        pipelineInfo.back().layout = pipelineLayout;
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 1;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void Graphics::AmbientLighting::render(const utils::FrameCommandBuffer& commandBuffer) const {
    const auto resourceIndex = commandBuffer.resourceIndex();
    LightPassPushConst pushConst{ parent.parameters.minAmbientFactor };
    pipeline.pushConstants(commandBuffer, pushConst);

    pipeline.bind(commandBuffer);
    pipeline.bindDescriptorSets(commandBuffer, {
        (*parent.parameters.in.camera)->getDescriptorSet(resourceIndex),
        parent.descriptorSets.at(resourceIndex.get()),
        (*parent.parameters.in.medium)->getDescriptorSet(resourceIndex)
    });
    vkCmdDraw(commandBuffer, 6, 1, 0, 0);
}

}
