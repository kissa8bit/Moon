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
    lightDescriptorSetLayout = interfaces::Light::createDescriptorSetLayout(device);
    objectDescriptorSetLayout = implementations::BaseObject::createDescriptorSetLayout(device);
    skeletonDescriptorSetLayout = interfaces::Skeleton::descriptorSetLayout(device);
    morphWeightsDescriptorSetLayout = interfaces::MorphWeights::descriptorSetLayout(device);
    materialDescriptorSetLayout = interfaces::Material::descriptorSetLayout(device);
    morphDeltasDescriptorSetLayout = interfaces::MorphDeltas::descriptorSetLayout(device);

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shadersNames.at(workflows::ShaderType::Vertex));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader };

    const auto bindingDescription = interfaces::VertexInputBindingDescriptionFromObjectType(type);
    const auto attributeDescriptions = interfaces::AttributeDescriptionsFromObjectType(type);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
        vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInputInfo.vertexBindingDescriptionCount = 1;
        vertexInputInfo.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributeDescriptions.size());
        vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
        vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions.data();

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_TRUE;
    rasterizer.depthBiasConstantFactor = 4.0f;
    rasterizer.depthBiasSlopeFactor = 1.5f;
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilEnable();

    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(0, nullptr);

    auto& pipelineDesc = pipelineDescs[type];

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_ALL;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(interfaces::Material::Buffer);
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = {
        lightDescriptorSetLayout,
        objectDescriptorSetLayout,
        skeletonDescriptorSetLayout,
        morphWeightsDescriptorSetLayout,
        materialDescriptorSetLayout,
        morphDeltasDescriptorSetLayout
    };
    pipelineDesc.pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts, pushConstantRange);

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
}

void ShadowGraphics::create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase&) {
    commandBuffers = commandPool.allocateCommandBuffers(parameters.imageInfo.Count);
    if(!created){
        createRenderPass();

        const workflows::ShaderNames shaderNames = {
            {workflows::ShaderType::Vertex, "shadow/shadowMapVert.spv"}
        };
        shadow.create(interfaces::ObjectType::animated, shaderNames, device, renderPass);
        shadow.create(interfaces::ObjectType::animated | interfaces::ObjectType::outlining, shaderNames, device, renderPass);

        const workflows::ShaderNames shaderSimpleNames = {
            {workflows::ShaderType::Vertex, "shadow/shadowMapSimpleVert.spv"}
        };
        shadow.create(interfaces::ObjectType::simple, shaderSimpleNames, device, renderPass);
        shadow.create(interfaces::ObjectType::simple | interfaces::ObjectType::outlining, shaderSimpleNames, device, renderPass);
        const workflows::ShaderNames shaderPBRNames = {
            {workflows::ShaderType::Vertex, "shadow/shadowMapPBRVert.spv"}
        };
        shadow.create(interfaces::ObjectType::pbr, shaderPBRNames, device, renderPass);
        shadow.create(interfaces::ObjectType::pbr | interfaces::ObjectType::outlining, shaderPBRNames, device, renderPass);

        created = true;
    }
    for (auto& [light, depthMap] : *shadow.depthMaps) {
        if(!light) continue;
        const auto lightProps = light->lightMask().property();
        depthMap.update();
    }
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

        for (const auto& object : *shadow.objects) {
            if (!object) continue;

            const auto mask = object->objectMask();
            const auto property = mask.property();
            const auto type = mask.type();
            const auto model = object->model();

            if (!property.has(interfaces::ObjectProperty::enable)) continue;
            if (!property.has(interfaces::ObjectProperty::enableShadow)) continue;
            if (!type.has_any(interfaces::ObjectType::Value::baseTypes)) continue;
            if (!model) continue;

            if (lightFrustum && !lightFrustum->isVisible(object->worldBoundingBox())) continue;

            if(shadow.pipelineDescs.find(type) == shadow.pipelineDescs.end()) continue;

            const auto& pipelineDesc = shadow.pipelineDescs.at(type);

            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineDesc.pipeline);

            utils::vkDefault::DescriptorSets descriptorSets = { lightSource->getDescriptorSet(resourceIndex), object->getDescriptorSet(resourceIndex) };
            model->render(object->getInstanceNumber(resourceIndex), commandBuffer, pipelineDesc.pipelineLayout, descriptorSets);
        }
    }

    vkCmdEndRenderPass(commandBuffer);
}

} // moon::workflows
