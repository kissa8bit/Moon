#include "bloom.h"

#include <utils/vkdefault.h>

namespace moon::workflows {

struct BloomPushConst{
    alignas(4) float srcWidth;
    alignas(4) float srcHeight;
    alignas(4) float filterRadius;
    alignas(4) float strength;
    alignas(4) float scale{ 1.0f };     // of the sum, the upsampling only
};

namespace {

// what the shader writes is there for the next one
void dispatch(const utils::CommandBuffer& commandBuffer, uint32_t width, uint32_t height) {
    commandBuffer.dispatch((width + 7) / 8, (height + 7) / 8);
    commandBuffer.waitForCompute();
}

}

BloomGraphics::BloomGraphics(BloomParameters& parameters)
    : parameters(parameters), threshold(parameters), downsample(parameters), upsample(parameters)
{}

const utils::Attachments& BloomGraphics::level(uint32_t index) const {
    return index == 0 ? *image : smaller.at(index - 1);
}

void BloomGraphics::Threshold::create(const utils::ShaderNames& shadersNames, const utils::Device& device) {
    const utils::Bindings bindings = {
        { utils::Binding::storageImage, utils::Binding::compute },
        { utils::Binding::storageImage, utils::Binding::compute }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ bindings })
        .set(utils::PushConstants{ sizeof(float) }));
}

void BloomGraphics::Resampling::create(const utils::ShaderNames& shadersNames, const utils::Device& device) {
    const utils::Bindings bindings = {
        { utils::Binding::writtenTexture, utils::Binding::compute },
        { utils::Binding::storageImage, utils::Binding::compute }
    };

    const uint32_t setCount = (parameters.attachmentsCount - 1) * parameters.imageInfo.Count;
    descriptorSets = utils::PassDescriptorSets(device, bindings, setCount);

    pipeline = utils::Pipeline(device, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ bindings })
        .set(utils::PushConstants{ sizeof(BloomPushConst) }));
}

void BloomGraphics::create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) {
    const auto& device = physicalDevice.device();
    auto spare = aDatabase.memoryOf(parameters.in.spent);
    const auto description = utils::ImageDescription()
        .set(utils::Format::rgba16Float)
        .set(utils::ImageUses{ utils::ImageUse::read, utils::ImageUse::written })
        .set(utils::Outside::edge);
    smaller.clear();
    for (uint32_t i = 1; i < parameters.attachmentsCount; i++) {
        utils::vkDefault::ImageInfo info = parameters.imageInfo;
            info.Extent = { std::max(info.Extent.width >> i, 1u), std::max(info.Extent.height >> i, 1u) };
        smaller.emplace_back(physicalDevice, info, description, &spare);
    }

    const utils::ShaderNames thresholdShaderNames = {
        {utils::ShaderType::Compute, "bloom/bloomThresholdComp.spv"}
    };
    threshold.create(thresholdShaderNames, device);

    const utils::ShaderNames downsampleShaderNames = {
        {utils::ShaderType::Compute, "bloom/bloomDownsampleComp.spv"}
    };
    downsample.create(downsampleShaderNames, device);

    const utils::ShaderNames upsampleShaderNames = {
        {utils::ShaderType::Compute, "bloom/bloomUpsampleComp.spv"}
    };
    upsample.create(upsampleShaderNames, device);
}

void BloomGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase)
{
    image = aDatabase.get(parameters.inOut.bloom);
    color = aDatabase.get(parameters.inOut.color);

    for (uint32_t i = 0; color && i < parameters.imageInfo.Count; i++) {
        threshold.descriptorSets.write(i, { color->resource(i), image->resource(i) });
    }

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        for (uint32_t l = 0; l < parameters.attachmentsCount - 1; l++) {
            const uint32_t setIndex = l * parameters.imageInfo.Count + i;
            downsample.descriptorSets.write(setIndex, { level(l).resource(i), level(l + 1).resource(i) });     // reads a level, writes the next one
            upsample.descriptorSets.write(setIndex, { level(l + 1).resource(i), level(l).resource(i) });       // the other way round
        }
    }
}

void BloomGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();

    if(!parameters.enable) {
        commandBuffer.clear(image->image(frameNumber));
        return;
    }

    const uint32_t mipCount = parameters.attachmentsCount;

    // the smaller levels wait as well: their memory may be that of the images read by the passes before
    std::vector<utils::ImageTransition> transitions;
    if (color) transitions.push_back({ color->image(frameNumber), utils::ImageState::read, utils::ImageState::written });
    transitions.push_back({ image->image(frameNumber), utils::ImageState::read, utils::ImageState::written });
    for (const auto& next : smaller) transitions.push_back({ next.image(frameNumber), utils::ImageState::unknown, utils::ImageState::written });
    commandBuffer.transition(transitions);

    if (color) {
        threshold.pipeline.bind(commandBuffer);
        threshold.pipeline.pushConstants(commandBuffer, parameters.threshold);
        threshold.pipeline.bindDescriptorSets(commandBuffer, { threshold.descriptorSets.at(commandBuffer) });
        dispatch(commandBuffer, parameters.imageInfo.Extent.width, parameters.imageInfo.Extent.height);
        commandBuffer.transition({ { color->image(frameNumber), utils::ImageState::written, utils::ImageState::read } });
    }

    // Downsample pass: the image -> level 1 -> ... -> level N-1
    uint32_t w = parameters.imageInfo.Extent.width;
    uint32_t h = parameters.imageInfo.Extent.height;

    downsample.pipeline.bind(commandBuffer);
    for (uint32_t level = 0; level < mipCount - 1; level++) {
        uint32_t setIndex = level * parameters.imageInfo.Count + frameNumber;

        BloomPushConst pushConst{ static_cast<float>(w), static_cast<float>(h), parameters.filterRadius, parameters.strength };
        downsample.pipeline.pushConstants(commandBuffer, pushConst);
        downsample.pipeline.bindDescriptorSets(commandBuffer, { downsample.descriptorSets.at(setIndex) });

        uint32_t dstW = std::max(w / 2, 1u);
        uint32_t dstH = std::max(h / 2, 1u);
        dispatch(commandBuffer, dstW, dstH);

        w = dstW;
        h = dstH;
    }

    // Upsample pass: level N-1 -> level N-2 -> ... -> the image (additive)
    upsample.pipeline.bind(commandBuffer);
    for (int32_t level = static_cast<int32_t>(mipCount) - 2; level >= 0; level--) {
        uint32_t setIndex = static_cast<uint32_t>(level) * parameters.imageInfo.Count + frameNumber;

        uint32_t dstW = std::max(parameters.imageInfo.Extent.width >> level, 1u);
        uint32_t dstH = std::max(parameters.imageInfo.Extent.height >> level, 1u);

        BloomPushConst pushConst{ 0.0f, 0.0f, parameters.filterRadius, parameters.strength };
        if (level == 0 && parameters.keepLight) {
            // the last one: the sum of all the levels back to the light that was emitted
            float gain = 0.0f, weight = 1.0f;
            for (uint32_t i = 0; i < mipCount; i++, weight *= parameters.strength) gain += weight;
            pushConst.scale = 1.0f / std::max(gain, 1e-3f);
        }
        upsample.pipeline.pushConstants(commandBuffer, pushConst);
        upsample.pipeline.bindDescriptorSets(commandBuffer, { upsample.descriptorSets.at(setIndex) });

        dispatch(commandBuffer, dstW, dstH);
    }

    // for those who read it next
    commandBuffer.transition({ { image->image(frameNumber), utils::ImageState::written, utils::ImageState::read } });
}

} // moon::workflows
