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

void Pipeline::bindDescriptorSets(const CommandBuffer& commandBuffer, const vkDefault::DescriptorSets& descriptorSets) const {
    vkCmdBindDescriptorSets(commandBuffer, bindPoint, pipelineLayout, 0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, nullptr);
}

void Pipeline::pushConstants(const CommandBuffer& commandBuffer, const void* data, uint32_t size) const {
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_ALL, 0, size, data);
}

const vkDefault::PipelineLayout& Pipeline::layout() const {
    return pipelineLayout;
}

Pipeline::operator const VkPipeline&() const {
    return pipeline;
}

} // moon::utils
