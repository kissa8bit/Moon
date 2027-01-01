#ifndef MOON_UTILS_PIPELINE_H
#define MOON_UTILS_PIPELINE_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

#include "commandBuffer.h"
#include "pipelineDescription.h"
#include "vkdefault.h"

namespace moon::utils {

struct RenderTarget;

// The shaders with all the states they work with, and the layout of what they read: the descriptor sets and the constants.
class Pipeline {
private:
    vkDefault::PipelineLayout pipelineLayout;
    vkDefault::Pipeline pipeline;
    VkPipelineBindPoint bindPoint{ VK_PIPELINE_BIND_POINT_GRAPHICS };

    void pushConstants(const CommandBuffer& commandBuffer, const void* data, uint32_t size) const;

public:
    Pipeline() = default;
    // the one that draws
    Pipeline(VkDevice device, const RenderTarget& target, const PipelineDescription& description);
    // the one that computes
    Pipeline(VkDevice device, const PipelineDescription& description);

    // the one that draws, not described yet
    Pipeline(VkDevice device, vkDefault::PipelineLayout&& pipelineLayout, const std::vector<VkGraphicsPipelineCreateInfo>& info);

    void bind(const CommandBuffer& commandBuffer) const;
    // from the set 0 on
    void bindDescriptorSets(const CommandBuffer& commandBuffer, const DescriptorSets& descriptorSets) const;
    // Every shader of it gets them: the range of the layout has to be of VK_SHADER_STAGE_ALL.
    template<typename Constants>
    void pushConstants(const CommandBuffer& commandBuffer, const Constants& constants) const {
        pushConstants(commandBuffer, &constants, static_cast<uint32_t>(sizeof(Constants)));
    }
};

} // moon::utils

#endif // MOON_UTILS_PIPELINE_H
