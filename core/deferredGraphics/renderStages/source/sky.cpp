#include "graphics.h"

#include <utils/operations.h>

namespace moon::deferredGraphics {

Graphics::Sky::Sky(const Lighting& parent, const interfaces::Objects* objects) : parent(parent), objects(objects) {}

void Graphics::Sky::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->sky.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline Graphics::Sky::createPipeline(const interfaces::ObjectShaders& shaders, VkDevice device, const utils::RenderPass& renderPass) const {
    // it is seen from inside
    return utils::Pipeline(device, { &renderPass, parent.parameters.imageInfo.Extent, 1 }, utils::PipelineDescription()
        .set(utils::Shaders{ parent.parameters.shadersPath, shaders.sky })
        .set(utils::Constants{ { 1, parent.separateAir() } })
        .set(shaders.allBindings({ interfaces::SceneSets::bindings(), parent.descriptorSets.layout().bindings }))
        .set(utils::PushConstants{ shaders.pushConstantSize })
        .set(shaders.vertexLayout)
        .set(utils::Cull::front)
        .set(parent.blends()));
}

void Graphics::Sky::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (!objects) return;

    for (const auto& object : *objects) {
        if (!object) continue;
        if (!object->properties().enable) continue;

        const auto found = pipelines.find(object->shaders());
        if (found == pipelines.end()) continue;
        const auto& pipeline = found->second;

        pipeline.bind(commandBuffer);
        object->render(commandBuffer, pipeline, {
            parent.parameters.in.scene->at(commandBuffer),
            parent.descriptorSets.at(commandBuffer),
            object->getDescriptorSet(commandBuffer)
        });
    }
}

}
