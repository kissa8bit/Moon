#include "layersCombiner.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

#include <iostream>

namespace moon::deferredGraphics {

LayersCombiner::LayersCombiner(LayersCombinerParameters& parameters) : combiner(parameters), parameters(parameters) {}

void LayersCombiner::createAttachments(utils::AttachmentsDatabase& aDatabase)
{
    const utils::vkDefault::ImageInfo f32Info = { parameters.imageInfo.Count, VK_FORMAT_R16G16B16A16_SFLOAT, parameters.imageInfo.Extent };
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    // the bloom works in these images, by compute shaders
    const VkClearValue clear{ {0.0f, 0.0f, 0.0f, 0.0f} };
    auto spare = aDatabase.memoryOf(parameters.in.spent);

    frame.color = utils::Attachments(physicalDevice, device, f32Info, usage | VK_IMAGE_USAGE_STORAGE_BIT, clear, utils::vkDefault::sampler(), &spare);
    frame.bloom = utils::Attachments(physicalDevice, device, f32Info, usage | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, clear, utils::vkDefault::edgeSampler(), &spare);
    aDatabase.addAttachmentData(parameters.out.color, &frame.color);
    aDatabase.addAttachmentData(parameters.out.bloom, &frame.bloom);
}

void LayersCombiner::Combiner::create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass)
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

void LayersCombiner::create(utils::AttachmentsDatabase& aDatabase) {
    createAttachments(aDatabase);
    renderPass = utils::RenderPass::color(device, { frame.color.format(), frame.bloom.format() });
    framebuffers = utils::Framebuffers(device, renderPass, { &frame.color, &frame.bloom });
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, interfaces::fullscreenShader()},
        {utils::ShaderType::Fragment, "layersCombiner/layersCombinerFrag.spv"}
    };
    combiner.create(shaderNames, device, renderPass);
    if (parameters.overlay) parameters.overlay->create(device, renderPass);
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
    if (overlaid) parameters.overlay->prepare(commandBuffer);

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
