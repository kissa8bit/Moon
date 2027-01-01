#include "graphics.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>

namespace moon::deferredGraphics {

Graphics::Base::Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects) 
    : parameters(parameters), layerIndex(layerIndex), objects(objects)
{}

void Graphics::Base::createDescriptors(VkDevice device) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);
}

void Graphics::Base::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    const utils::RenderTarget target{ &renderPass, parameters.imageInfo.Extent };
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->drawing.empty() || pipelines.count(shaders)) continue;

        const auto drawn = describe(*shaders);
        pipelines[shaders] = utils::Pipeline(device, target, drawn);
        if (!shaders->outlining.empty()) outlinedPipelines[shaders] = utils::Pipeline(device, target, utils::PipelineDescription(drawn).set(utils::Stencil::mark));
    }
}

utils::PipelineDescription Graphics::Base::describe(const interfaces::ObjectShaders& shaders) const {
    return utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shaders.drawing })
        .set(utils::Constants{ { 0, layerIndex.get() } })
        .set(shaders.allBindings({ interfaces::SceneSets::bindings(), descriptorSets.layout().bindings }))
        .set(utils::PushConstants{ shaders.pushConstantSize })
        .set(shaders.vertexLayout)
        .set(parameters.disableFaceCulling ? utils::Cull::none : utils::Cull::back)
        .set(utils::Depth::nearest)
        .set(utils::Blends(3, utils::Blend::replace));
}

void Graphics::Base::update(const utils::AttachmentsDatabase& aDatabase)
{
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
		const bool needPrevLayer = layerIndex > LayerIndex(0);
        const auto depthId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.depth : utils::AttachmentName("");
        const auto colorId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.color : utils::AttachmentName("");

        descriptorSets.write(i, {
            aDatabase.emptyResource(parameters.in.emptyCubeTexture),
            aDatabase.resource(depthId, i),
            aDatabase.resource(colorId, i)
        });
    }
}

void Graphics::Base::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!objects) return;

    const interfaces::Camera* cullingCamera = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr;

    const utils::Pipeline* boundPipeline = nullptr;
    for(const auto& object: *objects){
        if(!object) continue;

        if (!object->properties().enable) continue;
        const auto& ofKind = interfaces::isOutlined(*object) ? outlinedPipelines : pipelines;
        const auto found = ofKind.find(object->shaders());
        if (found == ofKind.end()) continue;

        if (cullingCamera && !cullingCamera->isVisible(object->worldBoundingBox())) continue;

        // the objects of one kind mostly go one after another
        const auto& pipeline = found->second;
        if (boundPipeline != &pipeline) {
            boundPipeline = &pipeline;
            pipeline.bind(commandBuffer);
        }

        const utils::DescriptorSets descriptors = {parameters.in.scene->at(commandBuffer), descriptorSets.at(commandBuffer), object->getDescriptorSet(commandBuffer)};
        object->render(commandBuffer, pipeline, descriptors, object->firstPrimitive());
    }
}

}
