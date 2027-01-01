#include "boundingBox.h"

namespace moon::workflows {

namespace {

// the push constants a box is drawn with
struct BoxConstants {
    math::box box;
    math::mat4 matrix;      // transposed for the shader
};

}

BoundingBoxGraphics::BoundingBoxGraphics(BoundingBoxParameters& parameters, const interfaces::Objects* objects) : parameters(parameters), box(parameters, objects) {}

void BoundingBoxGraphics::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase){
    frame = utils::Attachments(physicalDevice, parameters.imageInfo, utils::ImageDescription().set(utils::Format::rgba8));
    aDatabase.addAttachmentData(parameters.out.boundingBox, &frame);
}

void BoundingBoxGraphics::BoundingBox::create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass){
    const utils::Bindings bindings = { { utils::Binding::texture, utils::Binding::fragment } };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), bindings })
        .set(utils::PushConstants{ sizeof(BoxConstants) })
        .set(utils::Topology::lines)
        .set(utils::Blends{ utils::Blend::replace }));
}

void BoundingBoxGraphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabase);
    renderPass = utils::RenderPass::color(device, { &frame });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, "boundingBox/boundingBoxVert.spv"},
        {utils::ShaderType::Fragment, "boundingBox/boundingBoxFrag.spv"}
    };
    box.create(shaderNames, device, renderPass);
}

void BoundingBoxGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters.imageInfo.count; i++) {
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
