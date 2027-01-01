#include "sslr.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

SSLRGraphics::SSLRGraphics(SSLRParameters& parameters) :
    parameters(parameters), sslr(parameters)
{}

void SSLRGraphics::createAttachments(utils::AttachmentsDatabase& aDatabase){
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent };
    frame = utils::Attachments(physicalDevice, device, info, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    aDatabase.addAttachmentData(parameters.out.sslr, &frame);
}

void SSLRGraphics::SSLR::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), bindings })
        .set(utils::Blends{ utils::Blend::replace }));
}

void SSLRGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    createAttachments(aDatabase);
    renderPass = utils::RenderPass::color(device, { frame.format() });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "sslr/SSLRFrag.spv"}
    };
    sslr.create(shaderNames, device, renderPass);
}

void SSLRGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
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
