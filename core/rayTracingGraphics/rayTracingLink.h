#ifndef MOON_RAY_TRACING_GRAPHICS_RAYTRACINGLINK_H
#define MOON_RAY_TRACING_GRAPHICS_RAYTRACINGLINK_H

#include <vector>
#include <filesystem>

#include <utils/attachmentsDatabase.h>

#include <math/linearAlgebra.h>

#include <graphicsManager/graphicsInterface.h>

namespace moon::rayTracingGraphics {

struct RayTracingLinkParameters{
    struct{
        utils::AttachmentName color;
        utils::AttachmentName bloom;
        utils::AttachmentName boundingBox;
    }in;
    struct{}out;
    std::filesystem::path shadersPath;
    uint32_t resourceCount{ 0 };
};

class RayTracingLink {
private:
    RayTracingLinkParameters                parameters;

    utils::vkDefault::PipelineLayout        pipelineLayout;
    utils::vkDefault::Pipeline              pipeline;
    utils::vkDefault::DescriptorSetLayout   descriptorSetLayout;

    utils::vkDefault::DescriptorPool        descriptorPool;
    utils::DescriptorSets                   descriptorSets;

    graphicsManager::PositionInWindow       position;

    void createPipeline(VkDevice device, const utils::RenderTarget& window);
    void createDescriptors(VkDevice device, const moon::utils::AttachmentsDatabase& aDatabase);

public:
    RayTracingLink() = default;
    RayTracingLink(VkDevice device, const RayTracingLinkParameters& parameters, const utils::RenderTarget& window, const moon::utils::AttachmentsDatabase& aDatabase);
    void draw(const utils::FrameCommandBuffer& commandBuffer) const;
};

} // moon::rayTracingGraphics

#endif MOON_RAY_TRACING_GRAPHICS_RAYTRACINGLINK_H
