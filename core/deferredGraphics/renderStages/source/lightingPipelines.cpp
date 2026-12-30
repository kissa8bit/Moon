#include "graphics.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <interfaces/camera.h>

namespace moon::deferredGraphics {

std::vector<VkPipelineColorBlendAttachmentState> Graphics::Lighting::colorBlendAttachments() const {
    // Emission does not depend on the lights: the ambient pass writes it once per pixel. The light passes
    // leave the bloom attachment untouched, otherwise the glow grows with the number of lights.
    VkPipelineColorBlendAttachmentState bloomBlendAttachment = utils::vkDefault::colorBlendAttachmentState(VK_TRUE);
        bloomBlendAttachment.colorWriteMask = 0;

    std::vector<VkPipelineColorBlendAttachmentState> attachments = {
        utils::vkDefault::colorBlendAttachmentState(VK_TRUE),
        bloomBlendAttachment
    };
    if (separateAir()) attachments.push_back(utils::vkDefault::colorBlendAttachmentState(VK_TRUE));
    return attachments;
}

void Graphics::Lighting::createPipeline(interfaces::LightType type, interfaces::Scattering scattering, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass){
    const uint32_t constants[] = { static_cast<uint32_t>(scattering), separateAir() };
    const VkSpecializationMapEntry specializationMapEntries[] = { { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) } };
    const VkSpecializationInfo specializationInfo{ 2, specializationMapEntries, sizeof(constants), constants };

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Fragment), specializationInfo);
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();
    // The surfaces farther than the volume of the light are not lit by it, but its air is seen before them.
    depthStencil.depthTestEnable = scattering == interfaces::Scattering::off;
    depthStencil.depthWriteEnable = VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_GREATER;

    const auto blendAttachments = colorBlendAttachments();
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(blendAttachments.size()), blendAttachments.data());

    const auto lightDescriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, interfaces::Light::bindings());
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = {
        cameraDescriptorSetLayout,
        descriptorSets.layout(),
        shadowDescriptorSetLayout,
        mediumDescriptorSetLayout,
        lightDescriptorSetLayout
    };
    const std::vector<VkPushConstantRange> pushConstantRange = { { VK_SHADER_STAGE_ALL, 0, sizeof(int32_t) } };     // the steps
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts, pushConstantRange);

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
    pipelines[scattering][type] = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

}
