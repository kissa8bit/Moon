#include "shadow.h"

#include <optional>

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <utils/depthMap.h>

namespace moon::workflows {

ShadowGraphics::ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, const interfaces::DepthMaps* depthMaps) :
    parameters(parameters), shadow(parameters, objects, depthMaps)
{}

// Only those of the lights which have come or gone: the others may be in use by the frames on the way.
void ShadowGraphics::updateFramebuffers() {
    std::erase_if(framebuffersMap, [this](const auto& item) { return shadow.depthMaps->count(item.first) == 0; });
    for (const auto& [light, depthMap] : *shadow.depthMaps) {
        if (framebuffersMap.count(light)) continue;
        framebuffersMap[light] = utils::Framebuffers(device, renderPass, { &depthMap.attachments() });
    }
}

void ShadowGraphics::Shadow::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->shadow.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline ShadowGraphics::Shadow::createPipeline(const interfaces::ObjectShaders& shaders, VkDevice device, const utils::RenderPass& renderPass) const {
    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shaders.shadow.at(utils::ShaderType::Vertex));
    std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader };
    std::optional<utils::vkDefault::FragmentShaderModule> fragShader;
    if (shaders.shadow.count(utils::ShaderType::Fragment)) {
        fragShader.emplace(device, parameters.shadersPath / shaders.shadow.at(utils::ShaderType::Fragment));
        shaderStages.push_back(*fragShader);
    }

    const utils::VertexInput vertexInput(shaders.vertexLayout);
    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    rasterizer.cullMode = shaders.shadowOfFrontSides ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rasterizer.depthBiasEnable = VK_TRUE;
    rasterizer.depthBiasConstantFactor = 4.0f;
    rasterizer.depthBiasSlopeFactor = 1.5f;
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilEnable();

    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(0, nullptr);

    utils::vkDefault::PipelineLayout pipelineLayout(device, shaders.allBindings({ interfaces::Light::bindings() }), shaders.pushConstantSize);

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
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    return utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void ShadowGraphics::create(utils::AttachmentsDatabase&) {
    renderPass = utils::RenderPass::depth(device, VK_FORMAT_D32_SFLOAT);
}

void ShadowGraphics::updateScene() {
    shadow.createPipelines(device, renderPass);
    updateFramebuffers();
}

void ShadowGraphics::record(const utils::FrameCommandBuffer& commandBuffer) {
    const interfaces::Camera* cullingCamera = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr;

    for(const auto& [light, depthMap] : *shadow.depthMaps){
        if (cullingCamera && !cullingCamera->isVisible(light->worldBoundingBox())) continue;

        render(commandBuffer, light, framebuffersMap.at(light));
    }
}

void ShadowGraphics::render(const utils::FrameCommandBuffer& commandBuffer, const interfaces::Light* lightSource, const utils::Framebuffers& framebuffers)
{
    if (!shadow.objects) return;

    renderPass.begin(commandBuffer, framebuffers);

    if (const auto lightProps = lightSource->lightMask().property(); parameters.enable && lightProps.has(interfaces::LightProperty::enableShadow))
    {
        const utils::Pipeline* boundPipeline = nullptr;
        for (const auto& object : *shadow.objects) {
            if (!object) continue;

            const auto property = object->objectMask();
            if (!property.has(interfaces::ObjectProperty::enable)) continue;
            if (!property.has(interfaces::ObjectProperty::enableShadow)) continue;

            const auto found = shadow.pipelines.find(object->shaders());
            if (found == shadow.pipelines.end()) continue;
            if (!lightSource->isVisible(object->worldBoundingBox())) continue;

            // the objects of one kind mostly go one after another
            const auto& pipeline = found->second;
            if (boundPipeline != &pipeline) {
                boundPipeline = &pipeline;
                pipeline.bind(commandBuffer);
            }

            utils::DescriptorSets descriptorSets = { lightSource->getDescriptorSet(commandBuffer), object->getDescriptorSet(commandBuffer) };
            object->render(commandBuffer, pipeline, descriptorSets);
        }
    }

    renderPass.end(commandBuffer);
}

} // moon::workflows
