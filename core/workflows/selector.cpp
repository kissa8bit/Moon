#include "selector.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

SelectorGraphics::SelectorGraphics(SelectorParameters& parameters, utils::Cursor** cursor) : parameters(parameters), selector(parameters), cursor(cursor) {}

void SelectorGraphics::Selector::create(const utils::ShaderNames& shadersNames, VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(utils::vkDefault::bufferComputeLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::imageComputeLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
        bindings.push_back(utils::vkDefault::imageComputeLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    descriptorSets = utils::DescriptorSets(device, bindings, parameters.imageInfo.Count);

    const auto compShader = utils::vkDefault::ComputeShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Compute));

    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { descriptorSets.layout() };
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts);

    VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = compShader;
        pipelineInfo.layout = pipelineLayout;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void SelectorGraphics::create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) {
    commandBuffers = commandPool.allocate();
    if(parameters.enable && !created){
        const utils::ShaderNames shaderNames = {
            {utils::ShaderType::Compute, "selector/selectorComp.spv"}
        };
        selector.create(shaderNames, device);
        created = true;
    }
}

void SelectorGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    if (!parameters.enable || !created || !cursor) return;

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        auto descriptorSet = selector.descriptorSets.at(i);

        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR_T(writes, descriptorSet, (*cursor)->descriptorBufferInfo(), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(parameters.in.normal, i));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(parameters.in.depth, i, parameters.in.defaultDepthTexture));
        utils::descriptorSet::update(device, writes);
    }
}

void SelectorGraphics::updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();
    if (!parameters.enable) return;

    selector.pipeline.bind(commandBuffer);
    selector.pipeline.bindDescriptorSets(commandBuffer, { selector.descriptorSets.at(frameNumber) });
    vkCmdDispatch(commandBuffer, 1, 1, 1);
}

} // moon::workflows
