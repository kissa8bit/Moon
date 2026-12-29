#include "bloom.h"

#include <utils/operations.h>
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

VkDescriptorSetLayoutBinding storageImageBinding(uint32_t binding) {
    VkDescriptorSetLayoutBinding storageBinding{};
        storageBinding.binding = binding;
        storageBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        storageBinding.descriptorCount = 1;
        storageBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        storageBinding.pImmutableSamplers = VK_NULL_HANDLE;
    return storageBinding;
}

// what the shader writes is there for the next one
void dispatch(VkCommandBuffer commandBuffer, uint32_t width, uint32_t height) {
    vkCmdDispatch(commandBuffer, (width + 7) / 8, (height + 7) / 8, 1);

    VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
}

}

BloomGraphics::BloomGraphics(BloomParameters& parameters)
    : parameters(parameters), threshold(parameters), downsample(parameters), upsample(parameters)
{}

const utils::Attachments& BloomGraphics::level(uint32_t index) const {
    return index == 0 ? *image : smaller.at(index - 1);
}

void BloomGraphics::Threshold::create(const utils::ShaderNames& shadersNames, VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back(storageImageBinding(static_cast<uint32_t>(bindings.size())));
    bindings.push_back(storageImageBinding(static_cast<uint32_t>(bindings.size())));
    descriptorSets = utils::DescriptorSets(device, bindings, parameters.imageInfo.Count);

    const auto compShader = utils::vkDefault::ComputeShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Compute));

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_ALL;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(float);

    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { descriptorSets.layout() };
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts, pushConstantRange);

    VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = compShader;
        pipelineInfo.layout = pipelineLayout;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void BloomGraphics::Resampling::create(const utils::ShaderNames& shadersNames, VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back(utils::vkDefault::imageComputeLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    bindings.push_back(storageImageBinding(static_cast<uint32_t>(bindings.size())));

    const uint32_t setCount = (parameters.attachmentsCount - 1) * parameters.imageInfo.Count;
    descriptorSets = utils::DescriptorSets(device, bindings, setCount);

    const auto compShader = utils::vkDefault::ComputeShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Compute));

    std::vector<VkPushConstantRange> pushConstantRange;
    pushConstantRange.push_back(VkPushConstantRange{});
        pushConstantRange.back().stageFlags = VK_SHADER_STAGE_ALL;
        pushConstantRange.back().offset = 0;
        pushConstantRange.back().size = sizeof(BloomPushConst);

    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { descriptorSets.layout() };
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts, pushConstantRange);

    VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = compShader;
        pipelineInfo.layout = pipelineLayout;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void BloomGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    auto spare = aDatabase.memoryOf(parameters.in.spent);
    smaller.clear();
    for (uint32_t i = 1; i < parameters.attachmentsCount; i++) {
        utils::vkDefault::ImageInfo info = parameters.imageInfo;
            info.Format = VK_FORMAT_R16G16B16A16_SFLOAT;
            info.Extent = { std::max(info.Extent.width >> i, 1u), std::max(info.Extent.height >> i, 1u) };
        smaller.emplace_back(physicalDevice, device, info, usage, VkClearValue{}, utils::vkDefault::edgeSampler(), &spare);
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
        VkDescriptorImageInfo colorInfo{};
            colorInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            colorInfo.imageView = color->imageView(i);
        VkDescriptorImageInfo bloomInfo{};
            bloomInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            bloomInfo.imageView = image->imageView(i);

        utils::descriptorSet::Writes writes;
        utils::descriptorSet::write(writes, threshold.descriptorSets.at(i), colorInfo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        utils::descriptorSet::write(writes, threshold.descriptorSets.at(i), bloomInfo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        utils::descriptorSet::update(device, writes);
    }

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        for (uint32_t l = 0; l < parameters.attachmentsCount - 1; l++) {
            uint32_t setIndex = l * parameters.imageInfo.Count + i;

            // Downsample: read a level, write the next one
            {
                auto srcInfo = level(l).descriptorImageInfo(i);
                srcInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo dstInfo{};
                    dstInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    dstInfo.imageView = level(l + 1).imageView(i);
                    dstInfo.sampler = VK_NULL_HANDLE;

                utils::descriptorSet::Writes writes;
                utils::descriptorSet::write(writes, downsample.descriptorSets.at(setIndex), srcInfo);
                utils::descriptorSet::write(writes, downsample.descriptorSets.at(setIndex), dstInfo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                utils::descriptorSet::update(device, writes);
            }

            // Upsample: read the next level, write this one
            {
                auto srcInfo = level(l + 1).descriptorImageInfo(i);
                srcInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                VkDescriptorImageInfo dstInfo{};
                    dstInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    dstInfo.imageView = level(l).imageView(i);
                    dstInfo.sampler = VK_NULL_HANDLE;

                utils::descriptorSet::Writes writes;
                utils::descriptorSet::write(writes, upsample.descriptorSets.at(setIndex), srcInfo);
                utils::descriptorSet::write(writes, upsample.descriptorSets.at(setIndex), dstInfo, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
                utils::descriptorSet::update(device, writes);
            }
        }
    }
}

void BloomGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();

    if(!parameters.enable) {
        utils::texture::transitionLayout(commandBuffer, image->image(frameNumber),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_REMAINING_MIP_LEVELS, 0, 1);
        VkClearColorValue clearColor{};
        VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1 };
        vkCmdClearColorImage(commandBuffer, image->image(frameNumber), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearColor, 1, &range);
        utils::texture::transitionLayout(commandBuffer, image->image(frameNumber),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_REMAINING_MIP_LEVELS, 0, 1);
        return;
    }

    const uint32_t mipCount = parameters.attachmentsCount;

    // the smaller levels wait as well: their memory may be that of the images read by the passes before
    std::vector<VkImageMemoryBarrier> barriers;
    const auto begin = [&barriers](const VkImage& begun, VkImageLayout layout) {
        barriers.push_back(VkImageMemoryBarrier{});
            barriers.back().sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barriers.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barriers.back().oldLayout = layout;
            barriers.back().newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barriers.back().srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers.back().dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers.back().image = begun;
            barriers.back().subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    };
    if (color) begin(color->image(frameNumber), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    begin(image->image(frameNumber), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (const auto& next : smaller) begin(next.image(frameNumber), VK_IMAGE_LAYOUT_UNDEFINED);
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());

    if (color) {
        threshold.pipeline.bind(commandBuffer);
        threshold.pipeline.pushConstants(commandBuffer, parameters.threshold);
        threshold.pipeline.bindDescriptorSets(commandBuffer, { threshold.descriptorSets.at(frameNumber) });
        dispatch(commandBuffer, parameters.imageInfo.Extent.width, parameters.imageInfo.Extent.height);
        utils::texture::transitionLayout(commandBuffer, color->image(frameNumber),
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_REMAINING_MIP_LEVELS, 0, 1);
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
    utils::texture::transitionLayout(commandBuffer, image->image(frameNumber),
        VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_REMAINING_MIP_LEVELS, 0, 1);
}

} // moon::workflows
