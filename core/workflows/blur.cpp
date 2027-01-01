#include "blur.h"

namespace moon::workflows {

GaussianBlur::GaussianBlur(GaussianBlurParameters& parameters) : parameters(parameters), xblur(parameters), yblur(parameters) {}

void GaussianBlur::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase)
{
    const auto description = utils::ImageDescription().set(utils::Format::rgba16Float);
    auto spare = aDatabase.memoryOf(parameters.in.spent);
    bufferAttachment = utils::Attachments(physicalDevice, parameters.imageInfo, description, &spare);
    frame = utils::Attachments(physicalDevice, parameters.imageInfo, description, &spare);
    aDatabase.addAttachmentData(parameters.out.blur, &frame);
}

void GaussianBlur::Blur::create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass){
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ bindings })
        .set(utils::PushConstants{ sizeof(float) })
        .set(utils::Blends{ utils::Blend::replace }));
}

void GaussianBlur::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabasep) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabasep);
    renderPass = utils::RenderPass::color(device, { &frame });
    bufferFramebuffers = utils::Framebuffers(device, renderPass, { &bufferAttachment });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames xShaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "gaussianBlur/xBlurFrag.spv"}
    };
    xblur.create(xShaderNames, device, renderPass);
    const utils::ShaderNames yShaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "gaussianBlur/yBlurFrag.spv"}
    };
    yblur.create(yShaderNames, device, renderPass);
}

void GaussianBlur::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.count; i++) {
        xblur.descriptorSets.write(i, {
            aDatabase.resource(parameters.in.color, i),
            aDatabase.resource(parameters.in.depth, i)
        });
    }

    for (uint32_t i = 0; i < parameters.imageInfo.count; i++) {
        yblur.descriptorSets.write(i, {
            bufferAttachment.resource(i),
            aDatabase.resource(parameters.in.depth, i)
        });
    }
}

void GaussianBlur::Blur::draw(const utils::FrameCommandBuffer& commandBuffer) const {
    pipeline.pushConstants(commandBuffer, parameters.blurDepth);
    pipeline.bind(commandBuffer);
    pipeline.bindDescriptorSets(commandBuffer, { descriptorSets.at(commandBuffer) });
    commandBuffer.draw(6);
}

void GaussianBlur::record(const utils::FrameCommandBuffer& commandBuffer){

    if (parameters.enable) {
        renderPass.begin(commandBuffer, bufferFramebuffers);
        xblur.draw(commandBuffer);
        renderPass.end(commandBuffer);
    }

    // cleared anyway: the frame shows no blur when it is off
    renderPass.begin(commandBuffer, framebuffers);
    if (parameters.enable) yblur.draw(commandBuffer);
    renderPass.end(commandBuffer);
}

} // moon::workflows
