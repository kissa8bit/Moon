#include "graphics.h"

#include <utils/vkdefault.h>
#include <utils/depthMap.h>
#include <utils/operations.h>
#include <interfaces/camera.h>

#include "deferredAttachments.h"

namespace moon::deferredGraphics {

Graphics::Lighting::Lighting(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Lights* lightSources, const interfaces::DepthMaps* depthMaps)
    : parameters(parameters), layerIndex(layerIndex), lightSources(lightSources), depthMaps(depthMaps)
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

    cameraDescriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, interfaces::Camera::bindings());
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);
    shadowDescriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, utils::DepthMap::bindings());
    mediumDescriptorSetLayout = utils::vkDefault::DescriptorSetLayout(device, interfaces::Medium::bindings());
}

void Graphics::Lighting::create(VkDevice device, const utils::RenderPass& renderPass) {
    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "spotLightingPass/spotLightingVert.spv"},
            {utils::ShaderType::Fragment, "spotLightingPass/spotLightingCircleFrag.spv"}
        };
        createPipeline(interfaces::LightType::spotCircle, interfaces::Scattering::off, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::spotCircle, interfaces::Scattering::simple, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::spotCircle, interfaces::Scattering::traced, shaderNames, device, renderPass);
    }
    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "spotLightingPass/spotLightingVert.spv"},
            {utils::ShaderType::Fragment, "spotLightingPass/spotLightingSquareFrag.spv"}
        };
        createPipeline(interfaces::LightType::spotSquare, interfaces::Scattering::off, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::spotSquare, interfaces::Scattering::simple, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::spotSquare, interfaces::Scattering::traced, shaderNames, device, renderPass);
    }
    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "pointLightingPass/pointLightingVert.spv"},
            {utils::ShaderType::Fragment, "pointLightingPass/pointLightingFrag.spv"}
        };
        createPipeline(interfaces::LightType::pointLight, interfaces::Scattering::off, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::pointLight, interfaces::Scattering::simple, shaderNames, device, renderPass);
    }
    {
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Vertex, "directionalLightingPass/directionalLightingVert.spv"},
            {utils::ShaderType::Fragment, "directionalLightingPass/directionalLightingFrag.spv"}
        };
        createPipeline(interfaces::LightType::directional, interfaces::Scattering::off, shaderNames, device, renderPass);
        createPipeline(interfaces::LightType::directional, interfaces::Scattering::simple, shaderNames, device, renderPass);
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

void Graphics::Lighting::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!lightSources) return;
    if (!depthMaps) return;
    if (!parameters.in.camera || !*parameters.in.camera) return;
    if (!parameters.in.medium || !*parameters.in.medium) return;

    const auto resourceIndex = commandBuffer.resourceIndex();
    const auto frameNumber = resourceIndex.get();
    for(const auto& lightSource: *lightSources){
        if (!lightSource) continue;

        const auto& depthMap = depthMaps->find(lightSource) != depthMaps->end() ? depthMaps->at(lightSource) : depthMaps->at(parameters.in.nullDepthMapKey);

        const auto mask = lightSource->lightMask();
        const auto type = mask.type();

        const auto& pipeline = pipelines.at(lightSource->getScattering()).at(type);
        pipeline.bind(commandBuffer);
        pipeline.pushConstants(commandBuffer, parameters.scatteringSteps);
        pipeline.bindDescriptorSets(commandBuffer, {
            (*parameters.in.camera)->getDescriptorSet(resourceIndex),
            descriptorSets.at(frameNumber),
            depthMap.getDescriptorSet(resourceIndex),
            (*parameters.in.medium)->getDescriptorSet(resourceIndex),
            lightSource->getDescriptorSet(resourceIndex)
        });
        lightSource->render(commandBuffer);
    }
}

}
