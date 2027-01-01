#include "graphics.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::deferredGraphics {

utils::Blends Graphics::Lighting::blends() const {
    // Emission does not depend on the lights: the ambient pass writes it once per pixel. The light passes
    // leave the bloom as it is, otherwise the glow grows with the number of lights.
    utils::Blends result = { utils::Blend::add, utils::Blend::keep };
    if (separateAir()) result.push_back(utils::Blend::add);
    return result;
}

utils::Pipeline Graphics::Lighting::createPipeline(const utils::ShaderNames& shaderNames, interfaces::Scattering scattering, VkDevice device, const utils::RenderPass& renderPass) const {
    // of a volume the farther sides are drawn, the eye may be inside it
    return utils::Pipeline(device, { &renderPass, parameters.imageInfo.Extent, 1 }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shaderNames })
        .set(utils::Constants{ { 0, static_cast<uint32_t>(scattering) }, { 1, separateAir() } })
        .set(utils::SetLayouts{ interfaces::SceneSets::bindings(), descriptorSets.layout().bindings, interfaces::Light::bindings() })
        .set(utils::PushConstants{ sizeof(int32_t) })   // the steps
        .set(utils::Cull::front)
        // The surfaces farther than the volume of the light are not lit by it, but its air is seen before them.
        .set(scattering == interfaces::Scattering::off ? utils::Depth::behind : utils::Depth::off)
        .set(blends()));
}

}
