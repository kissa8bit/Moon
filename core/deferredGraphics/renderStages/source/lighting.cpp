#include "graphics.h"

#include <iostream>

#include <utils/vkdefault.h>
#include <utils/operations.h>

#include "deferredAttachments.h"

namespace moon::deferredGraphics {

Graphics::Lighting::Lighting(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Lights* lightSources)
    : parameters(parameters), layerIndex(layerIndex), lightSources(lightSources)
{}

bool Graphics::Lighting::separateAir() const {
    return parameters.separateAir && layerIndex == LayerIndex(0);
}

void Graphics::Lighting::createDescriptors(VkDevice device) {
    const utils::Bindings bindings = {
        { utils::Binding::attachment, utils::Binding::fragment },
        { utils::Binding::attachment, utils::Binding::fragment },
        { utils::Binding::depthAttachment, utils::Binding::fragment }
    };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);
}

void Graphics::Lighting::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* lightSource : *lightSources) {
        const auto& shaders = lightSource->shaders();
        if (pipelines.count(&shaders)) continue;

        for (const auto scattering : shaders.scatterings) pipelines[&shaders][scattering] = createPipeline(shaders.drawing, scattering, device, renderPass);
    }
}

void Graphics::Lighting::update(const utils::AttachmentsDatabase& aDatabase)
{
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++){
        const auto pref = layerPrefix(layerIndex);
        descriptorSets.write(i, {
            aDatabase.resource(pref + parameters.out.normal, i),
            aDatabase.resource(pref + parameters.out.color, i),
            aDatabase.resource(pref + parameters.out.depth, i)
        });
    }
}

const utils::Pipeline& Graphics::Lighting::pipelineOf(const interfaces::Light& light) const {
    const auto& ofKind = pipelines.at(&light.shaders());
    const auto found = ofKind.find(light.properties().scattering);
    if (found != ofKind.end()) return found->second;

    std::cerr << "[ Lighting::pipelineOf ] the lights of this kind have no such scattering, going without it" << std::endl;
    return ofKind.at(interfaces::Scattering::off);
}

void Graphics::Lighting::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!lightSources) return;

    for(const auto& lightSource: *lightSources){
        if (!lightSource) continue;

        const auto& pipeline = pipelineOf(*lightSource);
        pipeline.bind(commandBuffer);
        pipeline.pushConstants(commandBuffer, parameters.scatteringSteps);
        pipeline.bindDescriptorSets(commandBuffer, {
            parameters.in.scene->at(commandBuffer),
            descriptorSets.at(commandBuffer),
            lightSource->getDescriptorSet(commandBuffer)
        });
        lightSource->render(commandBuffer);
    }
}

}
