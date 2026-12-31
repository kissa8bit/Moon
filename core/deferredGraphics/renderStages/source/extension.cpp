#include "graphics.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/model.h>

namespace moon::deferredGraphics {

Graphics::OutliningExtension::OutliningExtension(const Graphics::Base& parent) : parent(parent) {}

void Graphics::OutliningExtension::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *parent.objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->outlining.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline Graphics::OutliningExtension::createPipeline(const interfaces::ObjectShaders& shaders, VkDevice device, const utils::RenderPass& renderPass) const {
    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parent.parameters.shadersPath / shaders.outlining.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parent.parameters.shadersPath / shaders.outlining.at(utils::ShaderType::Fragment));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    const utils::VertexInput vertexInput(shaders.vertexLayout);

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parent.parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parent.parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    if (parent.parameters.disableFaceCulling) rasterizer.cullMode = VK_CULL_MODE_NONE;
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    depthStencil.stencilTestEnable = VK_TRUE;
    depthStencil.back.compareOp = VK_COMPARE_OP_NOT_EQUAL;
    depthStencil.back.failOp = VK_STENCIL_OP_KEEP;
    depthStencil.back.depthFailOp = VK_STENCIL_OP_KEEP;
    depthStencil.back.passOp = VK_STENCIL_OP_REPLACE;
    depthStencil.back.compareMask = 0xff;
    depthStencil.back.writeMask = 0xff;
    depthStencil.back.reference = 1;
    depthStencil.front = depthStencil.back;

    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = {
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE)
    };
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()),colorBlendAttachment.data());

    utils::vkDefault::PipelineLayout pipelineLayout(device, shaders.allBindings({ interfaces::SceneSets::bindings(), parent.descriptorSets.layout().bindings }), shaders.pushConstantSize);

    std::vector<VkGraphicsPipelineCreateInfo> pipelineInfo;
    pipelineInfo.push_back(VkGraphicsPipelineCreateInfo{});
        pipelineInfo.back().sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.back().pNext = nullptr;
        pipelineInfo.back().stageCount = static_cast<uint32_t>(shaderStages.size());
        pipelineInfo.back().pStages = shaderStages.data();
        pipelineInfo.back().pVertexInputState = vertexInput;
        pipelineInfo.back().pInputAssemblyState = &inputAssembly;
        pipelineInfo.back().pViewportState = &viewportState;
        pipelineInfo.back().pRasterizationState = &rasterizer;
        pipelineInfo.back().pMultisampleState = &multisampling;
        pipelineInfo.back().pColorBlendState = &colorBlending;
        pipelineInfo.back().layout = pipelineLayout;
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
    return utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void Graphics::OutliningExtension::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!parent.objects) return;

    for(const auto& object: *parent.objects){
        if (!object) continue;

        if (!object->objectMask().has(interfaces::ObjectProperty::enable)) continue;
        if (!interfaces::isOutlined(*object)) continue;

        const utils::DescriptorSets descriptorSets = { parent.parameters.in.scene->at(commandBuffer), parent.descriptorSets.at(commandBuffer), object->getDescriptorSet(commandBuffer) };

        const auto found = pipelines.find(object->shaders());
        if (found == pipelines.end()) continue;
        const auto& pipeline = found->second;

        pipeline.bind(commandBuffer);

        object->render(commandBuffer, pipeline, descriptorSets);
    }
}

}
