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
    std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(utils::vkDefault::inAttachmentFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::inAttachmentFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::inAttachmentFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::inAttachmentFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));

    cameraDescriptorSetLayout = interfaces::Camera::createDescriptorSetLayout(device);
    descriptorSets = utils::DescriptorSets(device, bindings, parameters.imageInfo.Count);
    shadowDescriptorSetLayout = utils::DepthMap::createDescriptorSetLayout(device);
    mediumDescriptorSetLayout = interfaces::Medium::createDescriptorSetLayout(device);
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

void Graphics::Lighting::update(VkDevice device, const utils::AttachmentsDatabase& aDatabase)
{
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++){
        auto descriptorSet = descriptorSets.at(i);

        auto pref = layerPrefix(layerIndex);

        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR_T(writes, descriptorSet, aDatabase.descriptorImageInfo(pref + parameters.out.normal, i), VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        WRITE_DESCRIPTOR_T(writes, descriptorSet, aDatabase.descriptorImageInfo(pref + parameters.out.color, i), VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        WRITE_DESCRIPTOR_T(writes, descriptorSet, aDatabase.descriptorImageInfo(pref + parameters.out.emission, i), VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        auto depthInfo = aDatabase.descriptorImageInfo(pref + parameters.out.depth, i);
        depthInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        WRITE_DESCRIPTOR_T(writes, descriptorSet, depthInfo, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        utils::descriptorSet::update(device, writes);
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
        pipeline.pushConstants(commandBuffer, parameters.scatteringSteps);

        const utils::vkDefault::DescriptorSets descriptors = {
            (*parameters.in.camera)->getDescriptorSet(resourceIndex),
            descriptorSets.at(frameNumber),
            depthMap.descriptorSets().at(frameNumber),
            (*parameters.in.medium)->getDescriptorSet(resourceIndex)
        };
        lightSource->render(commandBuffer, descriptors, pipeline.layout(), pipeline);
    }
}

}
