#include "pipeline.h"

#include <utility>

namespace moon::utils {

Pipeline::Pipeline(VkDevice device, vkDefault::PipelineLayout&& pipelineLayout, const std::vector<VkGraphicsPipelineCreateInfo>& info)
    : pipelineLayout(std::move(pipelineLayout)), pipeline(device, info), bindPoint(VK_PIPELINE_BIND_POINT_GRAPHICS)
{}

Pipeline::Pipeline(VkDevice device, vkDefault::PipelineLayout&& pipelineLayout, const VkComputePipelineCreateInfo& info)
    : pipelineLayout(std::move(pipelineLayout)), pipeline(device, info), bindPoint(VK_PIPELINE_BIND_POINT_COMPUTE)
{}

void Pipeline::bind(const CommandBuffer& commandBuffer) const {
    vkCmdBindPipeline(commandBuffer, bindPoint, pipeline);
}

// they are bound as they lie: a copy for each draw is not worth it
static_assert(sizeof(DescriptorSet) == sizeof(VkDescriptorSet) && std::is_standard_layout_v<DescriptorSet>);

void Pipeline::bindDescriptorSets(const CommandBuffer& commandBuffer, const DescriptorSets& descriptorSets) const {
    vkCmdBindDescriptorSets(commandBuffer, bindPoint, pipelineLayout, 0, static_cast<uint32_t>(descriptorSets.size()),
        reinterpret_cast<const VkDescriptorSet*>(descriptorSets.data()), 0, nullptr);
}

void Pipeline::pushConstants(const CommandBuffer& commandBuffer, const void* data, uint32_t size) const {
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

} // moon::utils
