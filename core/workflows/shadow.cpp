#include "shadow.h"

#include <optional>

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <utils/depthMap.h>

#include <implementations/baseObject.h>

namespace moon::workflows {

ShadowGraphics::ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, interfaces::DepthMaps* depthMaps) :
    parameters(parameters), shadow(parameters, objects, depthMaps)
{}

void ShadowGraphics::createRenderPass()
{
    utils::vkDefault::RenderPass::AttachmentDescriptions attachments = { utils::Attachments::depthDescription(VK_FORMAT_D32_SFLOAT)};

    utils::vkDefault::SubpassInfos subpassInfos;
    auto& subpass = subpassInfos.emplace_back();
    subpass.depth = { VkAttachmentReference{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL} };

    renderPass = utils::vkDefault::RenderPass(device, attachments, subpassInfos, {});
}

void ShadowGraphics::Shadow::create(interfaces::ObjectType type, const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) {
    const auto shaders = implementations::BaseObject::meshShaders(type, {}, shadersNames);
    pipelines.types[type] = createPipeline(shaders, VK_CULL_MODE_BACK_BIT, device, renderPass);
    pipelines.types[type | interfaces::ObjectType::outlining] = createPipeline(shaders, VK_CULL_MODE_BACK_BIT, device, renderPass);
}

void ShadowGraphics::Shadow::createCustoms(VkDevice device, VkRenderPass renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->shadow.empty() || pipelines.customs.count(shaders)) continue;
        // their surfaces may be seen by the light from either side
        pipelines.customs[shaders] = createPipeline(*shaders, VK_CULL_MODE_NONE, device, renderPass);
    }
}

interfaces::PipelineDesc ShadowGraphics::Shadow::createPipeline(const interfaces::ObjectShaders& shaders, VkCullModeFlags cullMode, VkDevice device, VkRenderPass renderPass) const {
    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shaders.shadow.at(workflows::ShaderType::Vertex));
    std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader };
    std::optional<utils::vkDefault::FragmentShaderModule> fragShader;
    if (shaders.shadow.count(workflows::ShaderType::Fragment)) {
        fragShader.emplace(device, parameters.shadersPath / shaders.shadow.at(workflows::ShaderType::Fragment));
        shaderStages.push_back(*fragShader);
    }

    const VkPipelineVertexInputStateCreateInfo vertexInputInfo = shaders.vertexInput();
    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    rasterizer.cullMode = cullMode;
    rasterizer.depthBiasEnable = VK_TRUE;
    rasterizer.depthBiasConstantFactor = 4.0f;
    rasterizer.depthBiasSlopeFactor = 1.5f;
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilEnable();

    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(0, nullptr);

    interfaces::PipelineDesc pipelineDesc;
    pipelineDesc.pipelineLayout = shaders.createPipelineLayout(device, { lightDescriptorSetLayout });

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
        pipelineInfo.back().layout = pipelineDesc.pipelineLayout;
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    pipelineDesc.pipeline = utils::vkDefault::Pipeline(device, pipelineInfo);
    return pipelineDesc;
}

void ShadowGraphics::createDescriptors() {
    shadow.lightDescriptorSetLayout = interfaces::Light::createDescriptorSetLayout(device);
}

void ShadowGraphics::createPipelines() {
    shadow.create(interfaces::ObjectType::animated, {{workflows::ShaderType::Vertex, "shadow/shadowMapVert.spv"}}, device, renderPass);
    shadow.create(interfaces::ObjectType::simple, {{workflows::ShaderType::Vertex, "shadow/shadowMapSimpleVert.spv"}}, device, renderPass);
    shadow.create(interfaces::ObjectType::pbr, {{workflows::ShaderType::Vertex, "shadow/shadowMapPBRVert.spv"}}, device, renderPass);
}

void ShadowGraphics::create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase&) {
    commandBuffers = commandPool.allocateCommandBuffers(parameters.imageInfo.Count);
    if(!created){
        createRenderPass();
        createDescriptors();
        createPipelines();
        created = true;
    }
    for (auto& [light, depthMap] : *shadow.depthMaps) {
        if(!light) continue;
        const auto lightProps = light->lightMask().property();
        depthMap.update();
    }
}

void ShadowGraphics::requestUpdate() {
    if (created) shadow.createCustoms(device, renderPass);
    Workflow::requestUpdate();
}

void ShadowGraphics::updateCommandBuffer(utils::ResourceIndex resourceIndex) {
    const auto frameNumber = resourceIndex.get();
    if (!created) return;

    std::optional<math::Frustum> cullFrustum;
    if (const auto* cam = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr) {
        cullFrustum = cam->frustum();
    }

    for(const auto& [light, depthMap] : *shadow.depthMaps){
        if (!light) continue;

        if(framebuffersMap.find(&depthMap) == framebuffersMap.end()) {
            framebuffersMap[&depthMap].resize(parameters.imageInfo.Count);
            for (size_t i = 0; i < parameters.imageInfo.Count; i++) {
                VkFramebufferCreateInfo framebufferInfo{};
                framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
                framebufferInfo.renderPass = renderPass;
                framebufferInfo.attachmentCount = 1;
                framebufferInfo.pAttachments = &depthMap.attachments().imageView(i);
                framebufferInfo.width = parameters.imageInfo.Extent.width;
                framebufferInfo.height = parameters.imageInfo.Extent.height;
                framebufferInfo.layers = 1;
                framebuffersMap[&depthMap][i] = utils::vkDefault::Framebuffer(device, framebufferInfo);
            }
        }

        if (cullFrustum && !light->isVisibleFrom(*cullFrustum)) continue;

        render(resourceIndex, commandBuffers[frameNumber], light, depthMap, framebuffersMap[&depthMap][frameNumber]);
    }
}

void ShadowGraphics::render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer, const interfaces::Light* lightSource, const utils::DepthMap& depthMap, const utils::vkDefault::Framebuffer& framebuffer)
{
    const auto frameNumber = resourceIndex.get();
    if(!shadow.objects || !lightSource) return;

    std::vector<VkClearValue> clearValues;
    clearValues.push_back(depthMap.attachments().clearValue());

    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffer;
        renderPassInfo.renderArea.offset = {0,0};
        renderPassInfo.renderArea.extent = parameters.imageInfo.Extent;
        renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
        renderPassInfo.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    if (const auto lightProps = lightSource->lightMask().property(); parameters.enable && lightProps.has(interfaces::LightProperty::enableShadow))
    {
        const auto lightFrustum = lightSource->frustum();

        VkPipeline boundPipeline = VK_NULL_HANDLE;
        for (const auto& object : *shadow.objects) {
            if (!object) continue;

            const auto property = object->objectMask().property();
            if (!property.has(interfaces::ObjectProperty::enable)) continue;
            if (!property.has(interfaces::ObjectProperty::enableShadow)) continue;

            const auto* pipelineDesc = shadow.pipelines.find(*object);
            if (!pipelineDesc) continue;
            if (lightFrustum && !lightFrustum->isVisible(object->worldBoundingBox())) continue;

            // the objects of one kind mostly go one after another
            if (boundPipeline != pipelineDesc->pipeline) {
                boundPipeline = pipelineDesc->pipeline;
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, boundPipeline);
            }

            utils::vkDefault::DescriptorSets descriptorSets = { lightSource->getDescriptorSet(resourceIndex), object->getDescriptorSet(resourceIndex) };
            object->render(object->getInstanceNumber(resourceIndex), commandBuffer, pipelineDesc->pipelineLayout, descriptorSets);
        }
    }

    vkCmdEndRenderPass(commandBuffer);
}

} // moon::workflows
