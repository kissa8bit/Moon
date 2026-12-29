#include "graphics.h"

#include <implementations/skyboxObject.h>
#include <interfaces/camera.h>
#include <utils/operations.h>

namespace moon::deferredGraphics {

Graphics::Skybox::Skybox(const Lighting& parent, const interfaces::Objects* objects) : parent(parent), objects(objects) {}

void Graphics::Skybox::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass) {
    const VkBool32 separateAir = parent.separateAir();
    const VkSpecializationMapEntry specializationMapEntry{ 1, 0, sizeof(separateAir) };
    const VkSpecializationInfo specializationInfo{ 1, &specializationMapEntry, sizeof(separateAir), &separateAir };

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parent.parameters.shadersPath / shadersNames.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parent.parameters.shadersPath / shadersNames.at(utils::ShaderType::Fragment), specializationInfo);
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    // the sky is at the very end of the depth, and only what has nothing drawn is there too
    VkViewport viewport = utils::vkDefault::viewport({0,0}, parent.parameters.imageInfo.Extent);
        viewport.minDepth = 1.0f;
        viewport.maxDepth = 1.0f;
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parent.parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_FALSE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_EQUAL;

    const auto blendAttachments = parent.colorBlendAttachments();
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(blendAttachments.size()), blendAttachments.data());

    objectDescriptorSetLayout = implementations::SkyboxObject::createDescriptorSetLayout(device);
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { parent.cameraDescriptorSetLayout, objectDescriptorSetLayout, parent.mediumDescriptorSetLayout };
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts);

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

void Graphics::Skybox::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (!objects) return;

    const auto resourceIndex = commandBuffer.resourceIndex();
    pipeline.bind(commandBuffer);
    for (const auto& object : *objects) {
        if (!object) continue;

        const auto mask = object->objectMask();
        if (!mask.property().has(interfaces::ObjectProperty::enable)) continue;
        if (!mask.type().has(interfaces::ObjectType::Value::skybox)) continue;

        pipeline.bindDescriptorSets(commandBuffer, {
            (*parent.parameters.in.camera)->getDescriptorSet(resourceIndex),
            object->getDescriptorSet(resourceIndex),
            (*parent.parameters.in.medium)->getDescriptorSet(resourceIndex)
        });
        vkCmdDraw(commandBuffer, 36, 1, 0, 0);
    }
}

}
