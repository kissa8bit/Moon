#include "graphics.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>

namespace moon::deferredGraphics {

Graphics::OutliningExtension::OutliningExtension(const Graphics::Base& parent) : parent(parent) {}

void Graphics::OutliningExtension::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *parent.objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->outlining.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline Graphics::OutliningExtension::createPipeline(const interfaces::ObjectShaders& shaders, VkDevice device, const utils::RenderPass& renderPass) const {
    return utils::Pipeline(device, { &renderPass, parent.parameters.imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parent.parameters.shadersPath, shaders.outlining })
        .set(shaders.allBindings({ interfaces::SceneSets::bindings(), parent.descriptorSets.layout().bindings }))
        .set(utils::PushConstants{ shaders.pushConstantSize })
        .set(shaders.vertexLayout)
        .set(parent.parameters.disableFaceCulling ? utils::Cull::none : utils::Cull::back)
        .set(utils::Stencil::unmarked)
        .set(utils::Blends(3, utils::Blend::replace)));
}

void Graphics::OutliningExtension::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!parent.objects) return;

    for(const auto& object: *parent.objects){
        if (!object) continue;

        if (!object->properties().enable) continue;
        if (!interfaces::isOutlined(*object)) continue;

        const utils::DescriptorSets descriptorSets = { parent.parameters.in.scene->at(commandBuffer), parent.descriptorSets.at(commandBuffer), object->getDescriptorSet(commandBuffer) };

        const auto found = pipelines.find(object->shaders());
        if (found == pipelines.end()) continue;
        const auto& pipeline = found->second;

        pipeline.bind(commandBuffer);

        object->render(commandBuffer, pipeline, descriptorSets);
    }
}

}
