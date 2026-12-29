#include "graphics.h"

#include <utils/operations.h>

namespace moon::deferredGraphics {

Graphics::Graphics(
    GraphicsParameters& parameters,
    LayerIndex layerIndex,
    const interfaces::Objects* object,
    const interfaces::Lights* lightSources,
    const interfaces::DepthMaps* depthMaps)
    :   parameters(parameters),
        layerIndex(layerIndex),
        base(parameters, layerIndex, object),
        outlining(base),
        lighting(parameters, layerIndex, lightSources, depthMaps),
        ambientLighting(lighting),
        skybox(lighting, object)
{}

void Graphics::createAttachments(utils::AttachmentsDatabase& aDatabase) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    const utils::vkDefault::ImageInfo f32Info = { parameters.imageInfo.Count, VK_FORMAT_R32G32B32A32_SFLOAT, parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    const utils::vkDefault::ImageInfo f16Info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    // the dark colours need more of the 8 bits: a linear one goes by steps there, seen as stripes where it is brightly lit
    const utils::vkDefault::ImageInfo srgbInfo = { parameters.imageInfo.Count, VK_FORMAT_R8G8B8A8_SRGB, parameters.imageInfo.Extent, parameters.imageInfo.Samples };

    deferredAttachments.image = utils::Attachments(physicalDevice, device, f16Info, usage);
    deferredAttachments.bloom = utils::Attachments(physicalDevice, device, f16Info, usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (lighting.separateAir()) deferredAttachments.air = utils::Attachments(physicalDevice, device, f16Info, usage);
    deferredAttachments.normal = utils::Attachments(physicalDevice, device, f32Info, usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
    deferredAttachments.color = utils::Attachments(physicalDevice, device, srgbInfo, usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
    // float: the dark gradients of the glowing primitives need more than 8 bits of a linear colour
    deferredAttachments.emission = utils::Attachments(physicalDevice, device, f16Info, usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);

    const utils::vkDefault::ImageInfo depthImage = { parameters.imageInfo.Count, utils::image::depthStencilFormat(physicalDevice), parameters.imageInfo.Extent, parameters.imageInfo.Samples };
    deferredAttachments.depth = utils::Attachments(physicalDevice, device, depthImage, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, { { 1.0f, 0 } }, utils::vkDefault::depthSampler());

    const auto pref = layerPrefix(layerIndex);
    aDatabase.addAttachmentData(pref + parameters.out.image, &deferredAttachments.image);
    aDatabase.addAttachmentData(pref + parameters.out.bloom, &deferredAttachments.bloom);
    if (lighting.separateAir()) aDatabase.addAttachmentData(pref + parameters.out.air, &deferredAttachments.air);
    aDatabase.addAttachmentData(pref + parameters.out.normal, &deferredAttachments.normal);
    aDatabase.addAttachmentData(pref + parameters.out.color, &deferredAttachments.color);
    aDatabase.addAttachmentData(pref + parameters.out.emission, &deferredAttachments.emission);
    aDatabase.addAttachmentData(pref + parameters.out.depth, &deferredAttachments.depth);
}

void Graphics::createRenderPass()
{
    // what nobody reads after the pass is not written out of it
    const bool first = layerIndex == LayerIndex(0);
    const bool beforeNext = layerIndex.get() + 1 < parameters.layersCount;
    std::vector<VkFormat> lit;
    for (const auto* image : deferredAttachments.lit()) lit.push_back(image->format());
    renderPass = utils::RenderPass::deferred(device,
        lit,
        {
            { deferredAttachments.normal.format(), first && parameters.readAfterPass.normal },
            { deferredAttachments.color.format(), (first && parameters.readAfterPass.color) || beforeNext },
            { deferredAttachments.emission.format(), first && parameters.readAfterPass.emission }
        },
        { deferredAttachments.depth.format(), (first && parameters.readAfterPass.depth) || beforeNext });
}

// the sets of the passes, the pipelines are made for them; the outlining and the ambient light take those of their parents
void Graphics::createDescriptors() {
    base.createDescriptors(device);
    lighting.createDescriptors(device);
}

void Graphics::createPipelines() {
    const utils::ShaderNames baseShaderNames = {
        {utils::ShaderType::Vertex, "base/baseVert.spv"},
        {utils::ShaderType::Fragment, "base/baseFrag.spv"}
    };
    base.create(interfaces::ObjectType::animated, baseShaderNames, device, renderPass);

    const utils::ShaderNames baseSimpleShaderNames = {
        {utils::ShaderType::Vertex, "base/baseSimpleVert.spv"},
        {utils::ShaderType::Fragment, "base/baseFrag.spv"}
    };
    base.create(interfaces::ObjectType::simple, baseSimpleShaderNames, device, renderPass);

    const utils::ShaderNames basePBRShaderNames = {
        {utils::ShaderType::Vertex, "base/basePBRVert.spv"},
        {utils::ShaderType::Fragment, "base/baseFrag.spv"}
    };
    base.create(interfaces::ObjectType::pbr, basePBRShaderNames, device, renderPass);

    const utils::ShaderNames outliningShaderNames = {
        {utils::ShaderType::Vertex, "outlining/outliningVert.spv"},
        {utils::ShaderType::Fragment, "outlining/outliningFrag.spv"}
    };
    outlining.create(interfaces::ObjectType::animated, outliningShaderNames, device, renderPass);

    const utils::ShaderNames outliningSimpleShaderNames = {
        {utils::ShaderType::Vertex, "outlining/outliningSimpleVert.spv"},
        {utils::ShaderType::Fragment, "outlining/outliningFrag.spv"}
    };
    outlining.create(interfaces::ObjectType::simple, outliningSimpleShaderNames, device, renderPass);
    const utils::ShaderNames outliningPBRShaderNames = {
        {utils::ShaderType::Vertex, "outlining/outliningPBRVert.spv"},
        {utils::ShaderType::Fragment, "outlining/outliningFrag.spv"}
    };
    outlining.create(interfaces::ObjectType::pbr, outliningPBRShaderNames, device, renderPass);

    lighting.create(device, renderPass);

    const utils::ShaderNames ambientLightingShaderNames = {
        {utils::ShaderType::Vertex, "ambientLightingPass/ambientLightingVert.spv"},
        {utils::ShaderType::Fragment, "ambientLightingPass/ambientLightingFrag.spv"}
    };
    ambientLighting.create(ambientLightingShaderNames, device, renderPass);

    const utils::ShaderNames skyboxShaderNames = {
        {utils::ShaderType::Vertex, "skybox/skyboxVert.spv"},
        {utils::ShaderType::Fragment, "skybox/skyboxFrag.spv"}
    };
    skybox.create(skyboxShaderNames, device, renderPass);
}

void Graphics::create(utils::AttachmentsDatabase& aDatabase) {
    createAttachments(aDatabase);
    createRenderPass();
    framebuffers = utils::Framebuffers(device, renderPass, deferredAttachments.images());
    createDescriptors();
    createPipelines();
}

void Graphics::updateScene() {
    base.createCustoms(device, renderPass);
}

void Graphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    base.update(device, aDatabase);
    lighting.update(device, aDatabase);
}

void Graphics::record(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();
    renderPass.begin(commandBuffer, framebuffers, frameNumber);

    if (parameters.enable) {
        base.render(commandBuffer);
        outlining.render(commandBuffer);
    }

    renderPass.nextSubpass(commandBuffer);

    if (parameters.enable) {
        lighting.render(commandBuffer);
        ambientLighting.render(commandBuffer);
        skybox.render(commandBuffer);
    }

    renderPass.end(commandBuffer);
}

} // moon::deferredGraphics
