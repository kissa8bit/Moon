#ifndef MOON_WORKFLOWS_SCATTERING_H
#define MOON_WORKFLOWS_SCATTERING_H

#include <interfaces/camera.h>
#include <interfaces/light.h>
#include <interfaces/medium.h>
#include <interfaces/workflow.h>
#include <utils/descriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct ScatteringParameters : interfaces::WorkflowParameters{
    struct{
        interfaces::Camera** camera{nullptr};
        interfaces::Medium** medium{nullptr};
        utils::AttachmentName depth;
    }in;
    struct{
        utils::AttachmentName scattering;
    }out;
    int32_t steps{ 50 };
};

class Scattering : public interfaces::Workflow
{
private:
    ScatteringParameters& parameters;
    utils::Attachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct Lighting {
        const ScatteringParameters& parameters;
        const interfaces::Lights* lightSources{ nullptr };
        const interfaces::DepthMaps* depthMaps{ nullptr };

        std::unordered_map<interfaces::LightType, utils::Pipeline, interfaces::LightType::Hasher> pipelines;
        utils::DescriptorSets                     descriptorSets;
        utils::vkDefault::DescriptorSetLayout     cameraDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout     shadowDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout     mediumDescriptorSetLayout;

        Lighting(const ScatteringParameters& parameters, const interfaces::Lights* lightSources, const interfaces::DepthMaps* depthMaps)
            : parameters(parameters), lightSources(lightSources), depthMaps(depthMaps)
        {}

        void createPipeline(interfaces::LightType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer);
    }lighting;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);

public:
    Scattering(ScatteringParameters& parameters, const interfaces::Lights* lightSources = nullptr, const interfaces::DepthMaps* depthMaps = nullptr);

    void create(utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SCATTERING_H
