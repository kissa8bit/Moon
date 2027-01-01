#include "shadow.h"

#include <utils/depthMap.h>

namespace moon::workflows {

ShadowGraphics::ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, const interfaces::DepthMaps* depthMaps) :
    parameters(parameters), shadow(parameters, objects, depthMaps)
{}

// Only those of the lights which have come or gone: the others may be in use by the frames on the way.
void ShadowGraphics::updateFramebuffers(const utils::Device& device) {
    std::erase_if(framebuffersMap, [this](const auto& item) { return shadow.depthMaps->count(item.first) == 0; });
    for (const auto& [light, depthMap] : *shadow.depthMaps) {
        if (framebuffersMap.count(light)) continue;
        framebuffersMap[light] = utils::Framebuffers(device, renderPass, { &depthMap.attachments() });
    }
}

void ShadowGraphics::Shadow::createPipelines(const utils::Device& device, const utils::RenderPass& renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->shadow.empty() || pipelines.count(shaders)) continue;
        pipelines[shaders] = createPipeline(*shaders, device, renderPass);
    }
}

utils::Pipeline ShadowGraphics::Shadow::createPipeline(const interfaces::ObjectShaders& shaders, const utils::Device& device, const utils::RenderPass& renderPass) const {
    return utils::Pipeline(device, { &renderPass, parameters.imageInfo.extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shaders.shadow })
        .set(shaders.allBindings({ interfaces::Light::bindings() }))
        .set(utils::PushConstants{ shaders.pushConstantSize })
        .set(shaders.vertexLayout)
        .set(shaders.shadowOfFrontSides ? utils::Cull::back : utils::Cull::none)
        .set(utils::Depth::nearest)
        .set(utils::DepthBias{ 4.0f, 1.5f }));
}

void ShadowGraphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase&) {
    const auto& device = physicalDevice.device();
    renderPass = utils::RenderPass::depth(device);
}

void ShadowGraphics::updateScene(const utils::Device& device) {
    shadow.createPipelines(device, renderPass);
    updateFramebuffers(device);
}

void ShadowGraphics::record(const utils::FrameCommandBuffer& commandBuffer) {
    const interfaces::Camera* cullingCamera = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr;

    for(const auto& [light, depthMap] : *shadow.depthMaps){
        if (cullingCamera && !cullingCamera->isVisible(light->worldBoundingBox())) continue;

        render(commandBuffer, light, framebuffersMap.at(light));
    }
}

void ShadowGraphics::render(const utils::FrameCommandBuffer& commandBuffer, const interfaces::Light* lightSource, const utils::Framebuffers& framebuffers)
{
    if (!shadow.objects) return;

    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable && lightSource->properties().enableShadow)
    {
        const utils::Pipeline* boundPipeline = nullptr;
        for (const auto& object : *shadow.objects) {
            if (!object) continue;

            if (!object->properties().enable || !object->properties().enableShadow) continue;

            const auto found = shadow.pipelines.find(object->shaders());
            if (found == shadow.pipelines.end()) continue;
            if (!lightSource->isVisible(object->worldBoundingBox())) continue;

            // the objects of one kind mostly go one after another
            const auto& pipeline = found->second;
            if (boundPipeline != &pipeline) {
                boundPipeline = &pipeline;
                pipeline.bind(commandBuffer);
            }

            utils::DescriptorSets descriptorSets = { lightSource->getDescriptorSet(commandBuffer), object->getDescriptorSet(commandBuffer) };
            object->render(commandBuffer, pipeline, descriptorSets);
        }
    }

    renderPass.end(commandBuffer);
}

} // moon::workflows
