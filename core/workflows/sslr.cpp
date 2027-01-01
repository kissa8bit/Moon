#include "sslr.h"

namespace moon::workflows {

SSLRGraphics::SSLRGraphics(SSLRParameters& parameters) :
    parameters(parameters), sslr(parameters)
{}

void SSLRGraphics::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase){
    frame = utils::Attachments(physicalDevice, parameters.imageInfo, utils::ImageDescription().set(utils::Format::rgba16Float));
    aDatabase.addAttachmentData(parameters.out.sslr, &frame);
}

void SSLRGraphics::SSLR::create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), bindings })
        .set(utils::Blends{ utils::Blend::replace }));
}

void SSLRGraphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabase);
    renderPass = utils::RenderPass::color(device, { &frame });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "sslr/SSLRFrag.spv"}
    };
    sslr.create(shaderNames, device, renderPass);
}

void SSLRGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.count; i++) {
        sslr.descriptorSets.write(i, {
            aDatabase.resource(parameters.in.normal, i),
            aDatabase.resource(parameters.in.depth, i),
            aDatabase.resource(parameters.in.color, i)
        });
    }
}

void SSLRGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable) {
        sslr.pipeline.bind(commandBuffer);
        sslr.pipeline.bindDescriptorSets(commandBuffer, { parameters.in.scene->at(commandBuffer), sslr.descriptorSets.at(commandBuffer) });
        commandBuffer.draw(6);
    }

    renderPass.end(commandBuffer);
}

} // moon::workflows
