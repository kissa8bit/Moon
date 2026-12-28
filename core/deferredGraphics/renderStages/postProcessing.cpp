#include "postProcessing.h"

#include <utils/operations.h>

namespace moon::deferredGraphics {

namespace {

// must match PC in the both shaders
struct PostProcessingPushConst {
    graphicsManager::PositionInWindow position;
    uint32_t toneMapping;
    float exposure;
};

constexpr VkShaderStageFlags pushConstStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

}

PostProcessing::PostProcessing(VkDevice device, const std::filesystem::path& shadersPath, const graphicsManager::WindowTarget& window, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase) {
    createPipeline(device, shadersPath, window);
    createDescriptors(device, resourceCount, in, aDatabase);
}

void PostProcessing::createPipeline(VkDevice device, const std::filesystem::path& shadersPath, const graphicsManager::WindowTarget& window) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    descriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, bindings);

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, shadersPath / "postProcessing/postProcessingVert.spv");
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, shadersPath / "postProcessing/postProcessingFrag.spv");
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, window.extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, window.extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState();
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = {utils::vkDefault::colorBlendAttachmentState(VK_FALSE)};
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()),colorBlendAttachment.data());

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = pushConstStages;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(PostProcessingPushConst);
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { descriptorSetLayout };
    pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts, pushConstantRange);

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
        pipelineInfo.back().renderPass = window.renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    pipeline = utils::vkDefault::Pipeline(device, pipelineInfo);
}

void PostProcessing::createDescriptors(VkDevice device, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase) {
    descriptorPool = utils::vkDefault::DescriptorPool(device, { &descriptorSetLayout }, resourceCount);
    descriptorSets = descriptorPool.allocateDescriptorSets(descriptorSetLayout, resourceCount);

    for (uint32_t i = 0; i < resourceCount; i++) {
        auto descriptorSet = descriptorSets.at(i);

        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(in.baseColor, i));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(in.blur, i));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(in.bloom, i));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(in.boundingBox, i));
        utils::descriptorSet::update(device, writes);
    }
}

void PostProcessing::draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex, const graphicsManager::PositionInWindow& position, const PostProcessingParameters& parameters) const {
    const PostProcessingPushConst pushConst{ position, static_cast<uint32_t>(parameters.toneMapping), parameters.exposure };
    vkCmdPushConstants(commandBuffer, pipelineLayout, pushConstStages, 0, sizeof(pushConst), &pushConst);
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSets.at(resourceIndex.get()), 0, nullptr);
    vkCmdDraw(commandBuffer, 6, 1, 0, 0);
}

} // moon::deferredGraphics
