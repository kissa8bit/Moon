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
    const utils::vkDefault::ImageInfo info = { parameters.imageInfo.Count, VK_FORMAT_R8G8B8A8_UNORM, parameters.imageInfo.Extent };
    frame = utils::Attachments(physicalDevice, device, info);
    aDatabase.addAttachmentData(parameters.out.boundingBox, &frame);
}

void BoundingBoxGraphics::BoundingBox::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass){
    const utils::Bindings bindings = { { utils::Binding::texture, utils::Binding::fragment } };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), bindings })
        .set(utils::PushConstants{ sizeof(BoxConstants) })
        .set(utils::Topology::lines)
        .set(utils::Blends{ utils::Blend::replace }));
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
        if (!object->properties().enable) continue;

        for (const auto& [box, matrix] : object->worldBoxes()) {
            if (box.empty()) continue;
            pipeline.pushConstants(commandBuffer, BoxConstants{ box, transpose(matrix) });
            commandBuffer.draw(24);
        }
    }
}

}
