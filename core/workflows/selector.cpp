#include "selector.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

SelectorGraphics::SelectorGraphics(SelectorParameters& parameters, utils::Cursor** cursor) : parameters(parameters), selector(parameters), cursor(cursor) {}

void SelectorGraphics::Selector::create(const utils::ShaderNames& shadersNames, VkDevice device) {
    const utils::Bindings bindings = {
        { utils::Binding::storageBuffer, utils::Binding::compute },
        { utils::Binding::texture, utils::Binding::compute },
        { utils::Binding::texture, utils::Binding::compute }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    const auto compShader = utils::vkDefault::ComputeShaderModule(device, parameters.shadersPath / shadersNames.at(utils::ShaderType::Compute));

    std::vector<VkDescriptorSetLayout> descriptorSetLayouts = { descriptorSets.layout() };
    auto pipelineLayout = utils::vkDefault::PipelineLayout(device, descriptorSetLayouts);

    VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = compShader;
        pipelineInfo.layout = pipelineLayout;
    pipeline = utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void SelectorGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Compute, "selector/selectorComp.spv"}
    };
    selector.create(shaderNames, device);
}

void SelectorGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    if (!cursor || !*cursor) return;

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        selector.descriptorSets.write(i, {
            (*cursor)->resource(),
            aDatabase.resource(parameters.in.normal, i),
            aDatabase.resource(parameters.in.depth, i, parameters.in.defaultDepthTexture)
        });
    }
}

void SelectorGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    const auto frameNumber = commandBuffer.resourceIndex().get();
    if (!parameters.enable || !cursor || !*cursor) return;

    selector.pipeline.bind(commandBuffer);
    selector.pipeline.bindDescriptorSets(commandBuffer, { selector.descriptorSets.at(frameNumber) });
    vkCmdDispatch(commandBuffer, 1, 1, 1);
}

} // moon::workflows
