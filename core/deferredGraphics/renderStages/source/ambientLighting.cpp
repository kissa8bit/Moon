#include "graphics.h"

#include <utils/operations.h>

namespace moon::deferredGraphics {

struct LightPassPushConst{
    alignas(4) float minAmbientFactor;
};

Graphics::AmbientLighting::AmbientLighting(const Lighting& parent) : parent(parent) {}

void Graphics::AmbientLighting::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass){
    const bool separateAir = parent.separateAir();
    // the air dims what the geometry has emitted
    utils::Blends blends = { utils::Blend::screen, utils::Blend::multiply };
    if (separateAir) blends.push_back(utils::Blend::screen);

    pipeline = utils::Pipeline(device, { &renderPass, parent.parameters.imageInfo.Extent, 1 }, utils::PipelineDescription()
        .set(utils::Shaders{ parent.parameters.shadersPath, shadersNames })
        .set(utils::Constants{ { 1, separateAir } })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), parent.descriptorSets.layout().bindings })
        .set(utils::PushConstants{ sizeof(LightPassPushConst) })
        .set(blends));
}

void Graphics::AmbientLighting::render(const utils::FrameCommandBuffer& commandBuffer) const {
    LightPassPushConst pushConst{ parent.parameters.minAmbientFactor };
    pipeline.pushConstants(commandBuffer, pushConst);

    pipeline.bind(commandBuffer);
    pipeline.bindDescriptorSets(commandBuffer, {
        parent.parameters.in.scene->at(commandBuffer),
        parent.descriptorSets.at(commandBuffer)
    });
    commandBuffer.draw(6);
}

}
