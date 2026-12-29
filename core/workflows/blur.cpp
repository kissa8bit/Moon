#include "blur.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

GaussianBlur::GaussianBlur(GaussianBlurParameters& parameters) : parameters(parameters), xblur(parameters), yblur(parameters) {}

void GaussianBlur::createAttachments(utils::AttachmentsDatabase& aDatabase)
{
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent, VK_SAMPLE_COUNT_1_BIT };
    bufferAttachment = utils::Attachments(physicalDevice, device, info, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    frame = utils::Attachments(physicalDevice, device, info, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    aDatabase.addAttachmentData(parameters.out.blur, &frame);
}

void GaussianBlur::createRenderPass(){
    utils::vkDefault::RenderPass::AttachmentDescriptions attachments = {
        utils::Attachments::imageDescription(frame.format())
    };

    utils::vkDefault::SubpassInfos subpassInfos = utils::vkDefault::subpassInfos(static_cast<uint32_t>(attachments.size()));

    utils::vkDefault::RenderPass::SubpassDependencies dependencies;
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().dstSubpass = 0;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dependencies.back().srcAccessMask = 0;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // the pass along y reads the image of the one along x, both are in one command buffer
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = 0;
        dependencies.back().dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    renderPass = utils::RenderPass(device, { attachments, subpassInfos, dependencies });
}

void GaussianBlur::createFramebuffers(){
    bufferFramebuffers = utils::Framebuffers(device, renderPass, { &bufferAttachment });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
}

void GaussianBlur::Blur::create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass){
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));

    descriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, bindings);

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shadersNames.at(workflows::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shadersNames.at(workflows::ShaderType::Fragment));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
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
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(float);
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
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
    pipeline = utils::vkDefault::Pipeline(device, pipelineInfo);

    descriptorPool = utils::vkDefault::DescriptorPool(device, {&descriptorSetLayout}, parameters.imageInfo.Count);
    descriptorSets = descriptorPool.allocateDescriptorSets(descriptorSetLayout, parameters.imageInfo.Count);
}

void GaussianBlur::create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabasep) {
    commandBuffers = commandPool.allocate();
    if(!created){
        createAttachments(aDatabasep);
        createRenderPass();
        createFramebuffers();
        const workflows::ShaderNames xShaderNames = {
            {workflows::ShaderType::Vertex, "gaussianBlur/xBlurVert.spv"},
            {workflows::ShaderType::Fragment, "gaussianBlur/xBlurFrag.spv"}
        };
        xblur.create(xShaderNames, device, renderPass);
        const workflows::ShaderNames yShaderNames = {
            {workflows::ShaderType::Vertex, "gaussianBlur/yBlurVert.spv"},
            {workflows::ShaderType::Fragment, "gaussianBlur/yBlurFrag.spv"}
        };
        yblur.create(yShaderNames, device, renderPass);
        created = true;
    }
}

void GaussianBlur::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    if(!created) return;

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, xblur.descriptorSets.at(i), aDatabase.descriptorImageInfo(parameters.in.color, i));
        WRITE_DESCRIPTOR(writes, xblur.descriptorSets.at(i), aDatabase.descriptorImageInfo(parameters.in.depth, i));
        utils::descriptorSet::update(device, writes);
    }

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, yblur.descriptorSets.at(i), bufferAttachment.descriptorImageInfo(i));
        WRITE_DESCRIPTOR(writes, yblur.descriptorSets.at(i), aDatabase.descriptorImageInfo(parameters.in.depth, i));
        utils::descriptorSet::update(device, writes);
    }
}

void GaussianBlur::Blur::draw(const utils::FrameCommandBuffer& commandBuffer) const {
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float), &parameters.blurDepth);
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSets.at(commandBuffer.resourceIndex().get()), 0, nullptr);
    vkCmdDraw(commandBuffer, 6, 1, 0, 0);
}

void GaussianBlur::updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();

    if (parameters.enable) {
        renderPass.begin(commandBuffer, bufferFramebuffers, frameNumber);
        xblur.draw(commandBuffer);
        renderPass.end(commandBuffer);
    }

    // cleared anyway: the frame shows no blur when it is off
    renderPass.begin(commandBuffer, framebuffers, frameNumber);
    if (parameters.enable) yblur.draw(commandBuffer);
    renderPass.end(commandBuffer);
}

} // moon::workflows
