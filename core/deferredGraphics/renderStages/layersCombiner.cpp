#include "layersCombiner.h"

#include <iostream>

namespace moon::deferredGraphics {

LayersCombiner::LayersCombiner(LayersCombinerParameters& parameters) : combiner(parameters), parameters(parameters) {}

void LayersCombiner::createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase)
{
    // the bloom works in these images, by compute shaders
    const auto color = utils::ImageDescription()
        .set(utils::Format::rgba16Float)
        .set(utils::ImageUses{ utils::ImageUse::drawn, utils::ImageUse::read, utils::ImageUse::written });
    const auto bloom = utils::ImageDescription(color)
        .set(utils::ImageUses{ utils::ImageUse::drawn, utils::ImageUse::read, utils::ImageUse::written, utils::ImageUse::copyTarget })
        .set(utils::Outside::edge);
    auto spare = aDatabase.memoryOf(parameters.in.spent);

    frame.color = utils::Attachments(physicalDevice, parameters.imageInfo, color, &spare);
    frame.bloom = utils::Attachments(physicalDevice, parameters.imageInfo, bloom, &spare);
    aDatabase.addAttachmentData(parameters.out.color, &frame.color);
    aDatabase.addAttachmentData(parameters.out.bloom, &frame.bloom);
}

void LayersCombiner::Combiner::create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass)
{
	const uint32_t layersCount = parameters.layersCount.get();
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment, layersCount },
        { utils::Binding::texture, utils::Binding::fragment, layersCount },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, { &renderPass, parameters.imageInfo.Extent }, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::Constants{ { 0, layersCount } })
        .set(utils::SetLayouts{ bindings })
        .set(utils::Blends(LayersCombinerAttachments::size(), utils::Blend::replace)));
}

void LayersCombiner::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    createAttachments(physicalDevice, aDatabase);
    renderPass = utils::RenderPass::color(device, { &frame.color, &frame.bloom });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame.color, &frame.bloom });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "layersCombiner/layersCombinerFrag.spv"}
    };
    combiner.create(shaderNames, device, renderPass);
    if (parameters.overlay) parameters.overlay->create(physicalDevice, renderPass);
}

void LayersCombiner::updateDescriptors(
    const utils::AttachmentsDatabase& aDatabase) {
    if (parameters.overlay) parameters.overlay->updateDescriptors(aDatabase);

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++)
    {
        utils::ShaderResources colors, blooms;
        for (LayerIndex index{ 0 }; index < parameters.layersCount; index++) {
            colors.push_back(aDatabase.resource(layerPrefix(index) + parameters.in.color, i));
            blooms.push_back(aDatabase.resource(layerPrefix(index) + parameters.in.bloom, i));
        }
        combiner.descriptorSets.write(i, {
            utils::ShaderResource(colors),
            utils::ShaderResource(blooms),
            // added to the frame: without them nothing is added, not even alpha
            aDatabase.resource(parameters.in.sslr, i, parameters.in.transparentTexture),
            aDatabase.resource(parameters.in.ssao, i, parameters.in.whiteTexture),
            aDatabase.resource(layerPrefix(LayerIndex(0)) + parameters.in.air, i, parameters.in.transparentTexture)
        });
    }
}

void LayersCombiner::record(const utils::FrameCommandBuffer& commandBuffer){
    const bool overlaid = parameters.enable && parameters.overlay && parameters.overlay->isShown();
    if (overlaid) {
        parameters.overlay->prepare(commandBuffer);
        commandBuffer.waitForCopies();
    }

    renderPass.begin(commandBuffer, framebuffers);

    if (parameters.enable) {
        combiner.pipeline.bind(commandBuffer);
        combiner.pipeline.bindDescriptorSets(commandBuffer, { combiner.descriptorSets.at(commandBuffer) });
        commandBuffer.draw(6);
    }
    if (overlaid) parameters.overlay->draw(commandBuffer);

    renderPass.end(commandBuffer);
}

} // moon::deferredGraphics
