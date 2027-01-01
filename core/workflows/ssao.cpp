#include "ssao.h"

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

void SSAOGraphics::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase){
    frame = utils::Attachments(physicalDevice, parameters.imageInfo, utils::ImageDescription()
        .set(utils::Format::r8)
        .set(utils::ClearColor{ 1.0f }));   // nothing is shaded
    aDatabase.addAttachmentData(parameters.out.ssao, &frame);
}

void SSAOGraphics::SSAO::create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass) {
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

void SSAOGraphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabase);
    renderPass = utils::RenderPass::color(device, { &frame });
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
