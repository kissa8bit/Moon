#include "scattering.h"

#include <interfaces/camera.h>
#include <utils/operations.h>
#include <utils/depthMap.h>

namespace moon::workflows {

struct ScatteringPushConst {
    alignas(4) int32_t steps{ 50 };
};

Scattering::Scattering(ScatteringParameters& parameters, const interfaces::Lights* lightSources, const interfaces::DepthMaps* depthMaps) :
    parameters(parameters), lighting(parameters, lightSources, depthMaps)
{}

void Scattering::createAttachments(utils::AttachmentsDatabase& aDatabase){
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    frame = utils::Attachments(physicalDevice, device, info);
    aDatabase.addAttachmentData(parameters.out.scattering, &frame);
}

void Scattering::Lighting::createPipeline(interfaces::LightType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass) {
    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Fragment));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        colorBlendAttachment.blendEnable = VK_TRUE;
        colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_MIN;
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(1, &colorBlendAttachment);

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_ALL;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(ScatteringPushConst);
    const auto lightDescriptorSetLayout = interfaces::Light::createDescriptorSetLayout(device);
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = {
        cameraDescriptorSetLayout = interfaces::Camera::createDescriptorSetLayout(device),
        descriptorSets.layout(),
        shadowDescriptorSetLayout,
        mediumDescriptorSetLayout = interfaces::Medium::createDescriptorSetLayout(device),
        lightDescriptorSetLayout
    };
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
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    pipelines[type] = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void Scattering::create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) {
    commandBuffers = commandPool.allocate();
    if(created) return;

    createAttachments(aDatabase);
    renderPass = utils::RenderPass::color(device, { frame.format() });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });

    std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    lighting.descriptorSets = utils::DescriptorSets(device, bindings, parameters.imageInfo.Count);
    lighting.shadowDescriptorSetLayout = utils::DepthMap::createDescriptorSetLayout(device);

    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "scattering/scatteringSpotVert.spv"},
            {utils::ShaderType::Fragment, "scattering/scatteringSpotCircleFrag.spv"}
        };
        lighting.createPipeline(interfaces::LightType::spotCircle, shaderNames, device, renderPass);
    }
    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "scattering/scatteringSpotVert.spv"},
            {utils::ShaderType::Fragment, "scattering/scatteringSpotSquareFrag.spv"}
        };
        lighting.createPipeline(interfaces::LightType::spotSquare, shaderNames, device, renderPass);
    }

    created = true;
}

void Scattering::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    if (!created) return;

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++)
    {
        auto descriptorSet = lighting.descriptorSets.at(i);

        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(parameters.in.depth, i));
        utils::descriptorSet::update(device, writes);
    }
}

void Scattering::updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer){
    if (!parameters.in.camera || !*parameters.in.camera) return;
    if (!parameters.in.medium || !*parameters.in.medium) return;
    const auto resourceIndex = commandBuffer.resourceIndex();
    const auto frameNumber = resourceIndex.get();

    renderPass.begin(commandBuffer, framebuffers, frameNumber);

    if (parameters.enable && lighting.lightSources && lighting.depthMaps) {
        for(auto& lightSource: *lighting.lightSources){
            if (!lightSource) continue;

            const auto mask = lightSource->lightMask();
            const auto type = mask.type();

            if(lightSource->getScattering() != interfaces::Scattering::traced) continue;
            if(lighting.pipelines.find(type) == lighting.pipelines.end()) continue;
            if (lighting.depthMaps->find(lightSource) == lighting.depthMaps->end()) continue;

            const auto& pipeline = lighting.pipelines.at(type);
            const auto& depthMap = lighting.depthMaps->at(lightSource);

            ScatteringPushConst pushConst{ parameters.steps };
            pipeline.pushConstants(commandBuffer, pushConst);

            const utils::vkDefault::DescriptorSets descriptors = {
                (*parameters.in.camera)->getDescriptorSet(resourceIndex),
                lighting.descriptorSets.at(frameNumber),
                depthMap.descriptorSets().at(frameNumber),
                (*parameters.in.medium)->getDescriptorSet(resourceIndex)
            };
            lightSource->render(commandBuffer, descriptors, pipeline.layout(), pipeline);
        }
    }

    renderPass.end(commandBuffer);
}

} // moon::workflows
