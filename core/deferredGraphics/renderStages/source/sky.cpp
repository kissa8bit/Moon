#include "graphics.h"

#include <utils/operations.h>

namespace moon::deferredGraphics {

Graphics::Sky::Sky(const Lighting& parent, const interfaces::Objects* objects) : parent(parent), objects(objects) {}

void Graphics::Sky::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->sky.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline Graphics::Sky::createPipeline(const interfaces::ObjectShaders& shaders, VkDevice device, const utils::RenderPass& renderPass) const {
    const VkBool32 separateAir = parent.separateAir();
    const VkSpecializationMapEntry specializationMapEntry{ 1, 0, sizeof(separateAir) };
    const VkSpecializationInfo specializationInfo{ 1, &specializationMapEntry, sizeof(separateAir), &separateAir };

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parent.parameters.shadersPath / shaders.sky.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parent.parameters.shadersPath / shaders.sky.at(utils::ShaderType::Fragment), specializationInfo);
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parent.parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parent.parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    const utils::VertexInput vertexInput(shaders.vertexLayout);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    const auto blendAttachments = parent.colorBlendAttachments();
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(blendAttachments.size()), blendAttachments.data());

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
        pipelineInfo.back().subpass = 1;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    return utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void Graphics::Sky::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (!objects) return;

    for (const auto& object : *objects) {
        if (!object) continue;
        if (!object->objectMask().has(interfaces::ObjectProperty::enable)) continue;

        const auto found = pipelines.find(object->shaders());
        if (found == pipelines.end()) continue;
        const auto& pipeline = found->second;

        pipeline.bind(commandBuffer);
        object->render(commandBuffer, pipeline, {
            parent.parameters.in.scene->at(commandBuffer),
            parent.descriptorSets.at(commandBuffer),
            object->getDescriptorSet(commandBuffer)
        });
    }
}

}
