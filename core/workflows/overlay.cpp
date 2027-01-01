#include "overlay.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

void OverlayGraphics::createDescriptors() {
    // the depth and what it reads besides
    const utils::Bindings bindings(1 + reads().size(), { utils::Binding::texture, utils::Binding::fragment });
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters->imageInfo.Count);
}

utils::Pipeline OverlayGraphics::createPipeline(const interfaces::ObjectShaders& shaders) const {
    // the depth of the scene is tested in the shaders
    return utils::Pipeline(device, { renderPass, parameters->imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters->shadersPath, shaders.drawing })
        .set(shaders.allBindings({ interfaces::SceneSets::bindings(), descriptorSets.layout().bindings }))
        .set(utils::PushConstants{ shaders.pushConstantSize })
        .set(shaders.vertexLayout)
        .set(utils::Cull::back)
        .set(utils::Blends{ utils::Blend::over, utils::Blend::over }));
}

utils::DescriptorSets OverlayGraphics::passDescriptorSets(const utils::FrameCommandBuffer& commandBuffer) const {
    return { parameters->in.scene->at(commandBuffer), descriptorSets.at(commandBuffer) };
}

void OverlayGraphics::create(VkDevice newDevice, const utils::RenderPass& newRenderPass) {
    // the overlay of the application outlives the reset of the graphics: all is made anew, the frame may have another size
    device = newDevice;
    renderPass = &newRenderPass;
    createDescriptors();
    createPipelines();
}

void OverlayGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    for (uint32_t i = 0; i < parameters->imageInfo.Count; i++) {
        utils::ShaderResources resources = { aDatabase.resource(parameters->in.depth, i, parameters->in.defaultDepthTexture) };
        for (const auto& image : reads()) resources.push_back(aDatabase.resource(image, i));
        descriptorSets.write(i, resources);
    }
}

bool OverlayGraphics::isShown() const {
    return parameters->enable;
}

} // moon::workflows
