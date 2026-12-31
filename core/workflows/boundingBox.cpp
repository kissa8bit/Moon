#include "boundingBox.h"

#include <utils/vkdefault.h>
#include <utils/operations.h>

namespace moon::workflows {

namespace {

// the push constants a box is drawn with
struct BoxConstants {
    math::box box;
    math::mat4 matrix;      // transposed for the shader
};

}

BoundingBoxGraphics::BoundingBoxGraphics(BoundingBoxParameters& parameters, const interfaces::Objects* objects) : parameters(parameters), box(parameters, objects) {}

void BoundingBoxGraphics::createAttachments(utils::AttachmentsDatabase& aDatabase){
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R8G8B8A8_UNORM, parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    frame = utils::Attachments(physicalDevice, device, info);
    aDatabase.addAttachmentData(parameters.out.boundingBox, &frame);
}

void BoundingBoxGraphics::BoundingBox::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass){
    const utils::Bindings bindings = { { utils::Binding::texture, utils::Binding::fragment } };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Fragment));
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = { vertShader, fragShader };

    VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    VkPipelineDepthStencilStateCreateInfo depthStencil = utils::vkDefault::depthStencilDisable();
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = utils::vkDefault::vertexInputState();

    rasterizer.polygonMode = VK_POLYGON_MODE_LINE;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

    std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = {
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE)
    };
    VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()),colorBlendAttachment.data());

    utils::vkDefault::PipelineLayout pipelineLayout(device, {
        interfaces::SceneSets::bindings(),
        bindings
    }, sizeof(BoxConstants));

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
        pipelineInfo.back().pDepthStencilState = &depthStencil;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void BoundingBoxGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    createAttachments(aDatabase);
    renderPass = utils::RenderPass::color(device, { frame.format() });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, "boundingBox/boundingBoxVert.spv"},
        {utils::ShaderType::Fragment, "boundingBox/boundingBoxFrag.spv"}
    };
    box.create(shaderNames, device, renderPass);
}

void BoundingBoxGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        box.descriptorSets.write(i, { aDatabase.resource(parameters.in.depth, i, parameters.in.defaultDepthTexture) });
    }
}

void BoundingBoxGraphics::record(const utils::FrameCommandBuffer& commandBuffer){

    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable) {
        box.render(commandBuffer);
    }

    renderPass.end(commandBuffer);
}

void BoundingBoxGraphics::BoundingBox::render(const utils::FrameCommandBuffer& commandBuffer){
    if (!objects) return;

    pipeline.bind(commandBuffer);
    pipeline.bindDescriptorSets(commandBuffer, { parameters.in.scene->at(commandBuffer), descriptorSets.at(commandBuffer) });
    for(const auto& object: *objects){
        if (!object) continue;
        if (!object->objectMask().has(interfaces::ObjectProperty::enable)) continue;

        for (const auto& [box, matrix] : object->worldBoxes()) {
            if (box.min[0] > box.max[0]) continue;      // there is nothing in it
            pipeline.pushConstants(commandBuffer, BoxConstants{ box, transpose(matrix) });
            commandBuffer.draw(24);
        }
    }
}

}
