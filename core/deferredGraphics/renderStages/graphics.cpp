#include "graphics.h"

namespace moon::deferredGraphics {

Graphics::Graphics(
    GraphicsParameters& parameters,
    LayerIndex layerIndex,
    const interfaces::Objects* object,
    const interfaces::Lights* lightSources)
    :   parameters(parameters),
        layerIndex(layerIndex),
        base(parameters, layerIndex, object),
        outlining(base),
        lighting(parameters, layerIndex, lightSources),
        ambientLighting(lighting),
        sky(lighting, object)
{}

void Graphics::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    // the bloom is float as well: the dark gradients of the glowing primitives need more than 8 bits of a linear colour
    const auto lit = utils::ImageDescription().set(utils::Format::rgba16Float);
    const auto gBuffer = utils::ImageDescription().set(utils::ImageUses{ utils::ImageUse::drawn, utils::ImageUse::read, utils::ImageUse::input });

    const auto create = [&](const utils::ImageDescription& description) {
        return utils::Attachments(physicalDevice, parameters.imageInfo, description);
    };
    deferredAttachments.image = create(lit);
    deferredAttachments.bloom = create(lit);
    if (lighting.separateAir()) deferredAttachments.air = create(lit);
    deferredAttachments.normal = create(utils::ImageDescription(gBuffer).set(utils::Format::rgba32Float));
    // the dark colours need more of the 8 bits: a linear one goes by steps there, seen as stripes where it is brightly lit
    deferredAttachments.color = create(utils::ImageDescription(gBuffer).set(utils::Format::rgba8Srgb));
    deferredAttachments.depth = create(utils::ImageDescription(gBuffer).set(utils::Format::depthStencil).set(utils::Outside::edge));

    const auto pref = layerPrefix(layerIndex);
    aDatabase.addAttachmentData(pref + parameters.out.image, &deferredAttachments.image);
    aDatabase.addAttachmentData(pref + parameters.out.bloom, &deferredAttachments.bloom);
    if (lighting.separateAir()) aDatabase.addAttachmentData(pref + parameters.out.air, &deferredAttachments.air);
    aDatabase.addAttachmentData(pref + parameters.out.normal, &deferredAttachments.normal);
    aDatabase.addAttachmentData(pref + parameters.out.color, &deferredAttachments.color);
    aDatabase.addAttachmentData(pref + parameters.out.depth, &deferredAttachments.depth);
}

void Graphics::createRenderPass(const utils::Device& device)
{
    // what nobody reads after the pass is not written out of it
    const bool first = layerIndex == LayerIndex(0);
    const bool beforeNext = layerIndex.get() + 1 < parameters.layersCount;
    std::vector<utils::RenderPass::LitImage> lit;
    for (const auto* image : deferredAttachments.lit()) lit.push_back({ image, image == &deferredAttachments.bloom });
    renderPass = utils::RenderPass::deferred(device,
        lit,
        {
            { &deferredAttachments.normal, first && parameters.readAfterPass.normal },
            { &deferredAttachments.color, (first && parameters.readAfterPass.color) || beforeNext }
        },
        { &deferredAttachments.depth, (first && parameters.readAfterPass.depth) || beforeNext });
}

// the sets of the passes, the pipelines are made for them; the outlining and the ambient light take those of their parents
void Graphics::createDescriptors(const utils::Device& device) {
    base.createDescriptors(device);
    lighting.createDescriptors(device);
}

void Graphics::createPipelines(const utils::Device& device) {
    const utils::ShaderNames ambientLightingShaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "ambientLightingPass/ambientLightingFrag.spv"}
    };
    ambientLighting.create(ambientLightingShaderNames, device, renderPass);
}

void Graphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabase);
    createRenderPass(device);
    framebuffers = utils::Framebuffers(device, renderPass, deferredAttachments.images());
    createDescriptors(device);
    createPipelines(device);
}

void Graphics::updateScene(const utils::Device& device) {
    base.createPipelines(device, renderPass);
    outlining.createPipelines(device, renderPass);
    lighting.createPipelines(device, renderPass);
    sky.createPipelines(device, renderPass);
}

void Graphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    base.update(aDatabase);
    lighting.update(aDatabase);
}

void Graphics::record(const utils::FrameCommandBuffer& commandBuffer){
    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable) {
        base.render(commandBuffer);
        outlining.render(commandBuffer);
    }

    renderPass.nextSubpass(commandBuffer);

    if (parameters.enable) {
        lighting.render(commandBuffer);
        ambientLighting.render(commandBuffer);
        sky.render(commandBuffer);
    }

    renderPass.end(commandBuffer);
}

} // moon::deferredGraphics
