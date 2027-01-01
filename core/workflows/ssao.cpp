#include "ssao.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

struct SSAOPushConst {
    alignas(4) int32_t kernelSize { 32 };
    alignas(4) float   radius     { 0.5f };
    alignas(4) float   aoFactor   { 1.0f };
    alignas(4) float   aoPower    { 2.0f };
};

SSAOGraphics::SSAOGraphics(SSAOParameters& parameters) :
    parameters(parameters), ssao(parameters)
{}

void SSAOGraphics::createAttachments(utils::AttachmentsDatabase& aDatabase){
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R8_UNORM, parameters.imageInfo.Extent };
    frame = utils::Attachments(physicalDevice, device, info, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, { {1.0f} });
    aDatabase.addAttachmentData(parameters.out.ssao, &frame);
}

void SSAOGraphics::SSAO::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), bindings })
        .set(utils::PushConstants{ sizeof(SSAOPushConst) })
        .set(utils::Blends{ utils::Blend::replace }));
}

void SSAOGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    createAttachments(aDatabase);
    renderPass = utils::RenderPass::color(device, { frame.format() });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "ssao/SSAOFrag.spv"}
    };
    ssao.create(shaderNames, device, renderPass);
}

void SSAOGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        ssao.descriptorSets.write(i, {
            aDatabase.resource(parameters.in.normal, i),
            aDatabase.resource(parameters.in.color, i),
            aDatabase.resource(parameters.in.depth, i, parameters.in.defaultDepthTexture)
        });
    }
}

void SSAOGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable) {
        SSAOPushConst pushConst{ parameters.kernelSize, parameters.radius, parameters.aoFactor, parameters.aoPower };
        ssao.pipeline.pushConstants(commandBuffer, pushConst);
        ssao.pipeline.bind(commandBuffer);
        ssao.pipeline.bindDescriptorSets(commandBuffer, { parameters.in.scene->at(commandBuffer), ssao.descriptorSets.at(commandBuffer) });
        commandBuffer.draw(6);
    }

    renderPass.end(commandBuffer);
}

} // moon::workflows
