#ifndef MOON_WORKFLOWS_SSAO_H
#define MOON_WORKFLOWS_SSAO_H

#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::interfaces { class Camera; }

namespace moon::workflows {

struct SSAOParameters : interfaces::WorkflowParameters{
    struct{
        interfaces::Camera** camera{nullptr};
        utils::AttachmentName normal;
        utils::AttachmentName color;
        utils::AttachmentName depth;
        utils::ImageName defaultDepthTexture;
    }in;
    struct{
        utils::AttachmentName ssao;
    }out;

    int32_t kernelSize { 32 };
    float   radius     { 0.5f };
    float   aoFactor   { 1.0f };
    float   aoPower    { 4.0f };
};

class SSAOGraphics : public interfaces::Workflow
{
private:
    SSAOParameters& parameters;
    utils::Attachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct SSAO {
        const SSAOParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        SSAO(const SSAOParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
    } ssao;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);

public:
    SSAOGraphics(SSAOParameters& parameters);

    void create(utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SSAO_H
