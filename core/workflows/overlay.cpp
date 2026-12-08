#include "overlay.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

OverlayGraphics::OverlayGraphics(OverlayParameters& parameters)
    : parameters(parameters)
{}

void OverlayGraphics::createAttachments(utils::AttachmentsDatabase& aDatabase) {
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    utils::createAttachments(physicalDevice, device, info, frame.size(), &frame, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    aDatabase.addAttachmentData(parameters.out.color, &frame.color);
    aDatabase.addAttachmentData(parameters.out.bloom, &frame.bloom);
}

void OverlayGraphics::createRenderPass() {
    const utils::vkDefault::RenderPass::AttachmentDescriptions attachments = {
        utils::Attachments::imageDescription(frame.color.format()),
        utils::Attachments::imageDescription(frame.bloom.format())
    };

    const utils::vkDefault::SubpassInfos subpassInfos = utils::vkDefault::subpassInfos(static_cast<uint32_t>(attachments.size()));

    utils::vkDefault::RenderPass::SubpassDependencies dependencies;
    dependencies.push_back(VkSubpassDependency{});
        dependencies.back().srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies.back().dstSubpass = 0;
        dependencies.back().srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies.back().dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    renderPass = utils::vkDefault::RenderPass(device, attachments, subpassInfos, dependencies);
}

void OverlayGraphics::createFramebuffers() {
    framebuffers.resize(parameters.imageInfo.Count);
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        const std::vector<VkImageView> views = { frame.color.imageView(i), frame.bloom.imageView(i) };
        VkFramebufferCreateInfo framebufferInfo{};
            framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebufferInfo.renderPass = renderPass;
            framebufferInfo.attachmentCount = static_cast<uint32_t>(views.size());
            framebufferInfo.pAttachments = views.data();
            framebufferInfo.width = parameters.imageInfo.Extent.width;
            framebufferInfo.height = parameters.imageInfo.Extent.height;
            framebufferInfo.layers = 1;
        framebuffers[i] = utils::vkDefault::Framebuffer(device, framebufferInfo);
    }
}

void OverlayGraphics::createPipeline(const ShaderNames& shaderNames, const std::vector<VkDescriptorSetLayoutBinding>& moreBindings,
                                     const std::vector<VkDescriptorSetLayout>& moreSetLayouts) {
    const VkViewport viewport = utils::vkDefault::viewport({ 0,0 }, parameters.imageInfo.Extent);
    const VkRect2D scissor = utils::vkDefault::scissor({ 0,0 }, parameters.imageInfo.Extent);
    const VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    // the geometry is built by the shaders
    const VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();
    const VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    const VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    const VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    // the depth of the scene is tested in the shaders
    const VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();

    // premultiplied, one over another
    VkPipelineColorBlendAttachmentState over = utils::vkDefault::colorBlendAttachmentState(VK_TRUE);
        over.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        over.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        over.alphaBlendOp = VK_BLEND_OP_ADD;
    const std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = { over, over };
    const VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()), colorBlendAttachment.data());

    std::vector<VkDescriptorSetLayoutBinding> bindings = { utils::vkDefault::imageFragmentLayoutBinding(0, 1) };
    bindings.insert(bindings.end(), moreBindings.begin(), moreBindings.end());
    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = {
        cameraDescriptorSetLayout = interfaces::Camera::createDescriptorSetLayout(device),
        descriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, bindings)
    };
    descriptorSetLayouts.insert(descriptorSetLayouts.end(), moreSetLayouts.begin(), moreSetLayouts.end());
    pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts);

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shaderNames.at(workflows::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shaderNames.at(workflows::ShaderType::Fragment));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    std::vector<VkGraphicsPipelineCreateInfo> pipelineInfo;
    pipelineInfo.push_back(VkGraphicsPipelineCreateInfo{});
        pipelineInfo.back().sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.back().stageCount = static_cast<uint32_t>(shaderStages.size());
        pipelineInfo.back().pStages = shaderStages.data();
        pipelineInfo.back().pVertexInputState = &vertexInputInfo;
        pipelineInfo.back().pInputAssemblyState = &inputAssembly;
        pipelineInfo.back().pViewportState = &viewportState;
        pipelineInfo.back().pRasterizationState = &rasterizer;
        pipelineInfo.back().pMultisampleState = &multisampling;
        pipelineInfo.back().pColorBlendState = &colorBlending;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
        pipelineInfo.back().layout = pipelineLayout;
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
    pipeline = utils::vkDefault::Pipeline(device, pipelineInfo);

    descriptorPool = utils::vkDefault::DescriptorPool(device, { &descriptorSetLayout }, parameters.imageInfo.Count);
    descriptorSets = descriptorPool.allocateDescriptorSets(descriptorSetLayout, parameters.imageInfo.Count);
}

void OverlayGraphics::create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) {
    commandBuffers = commandPool.allocateCommandBuffers(parameters.imageInfo.Count);
    if (!created) {
        createAttachments(aDatabase);
        createRenderPass();
        createFramebuffers();
        createPipelines();
        created = true;
    }
}

void OverlayGraphics::updateDescriptors(const utils::BuffersDatabase&, const utils::AttachmentsDatabase& aDatabase) {
    if (!created) return;
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptorSets[i], aDatabase.descriptorImageInfo(parameters.in.depth, i, parameters.in.defaultDepthTexture));
        utils::descriptorSet::update(device, writes);
    }
}

void OverlayGraphics::updateCommandBuffer(utils::ResourceIndex resourceIndex) {
    if (!created) return;
    const auto frameNumber = resourceIndex.get();
    auto& commandBuffer = commandBuffers[frameNumber];

    const std::vector<VkClearValue> clearValues = { frame.color.clearValue(), frame.bloom.clearValue() };
    VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = framebuffers[frameNumber];
        renderPassInfo.renderArea.offset = { 0,0 };
        renderPassInfo.renderArea.extent = parameters.imageInfo.Extent;
        renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
        renderPassInfo.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    // cleared anyway: the frame shows no overlay of the frames before
    if (parameters.enable && parameters.in.camera && *parameters.in.camera) {
        const utils::vkDefault::DescriptorSets shared = { (*parameters.in.camera)->getDescriptorSet(resourceIndex), descriptorSets[frameNumber] };
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, static_cast<uint32_t>(shared.size()), shared.data(), 0, nullptr);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        draw(commandBuffer, resourceIndex);
    }

    vkCmdEndRenderPass(commandBuffer);
}

} // moon::workflows
