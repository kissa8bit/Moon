#ifndef MOON_WORKFLOWS_SSAO_H
#define MOON_WORKFLOWS_SSAO_H

#include "workflow.h"

namespace moon::interfaces { class Camera; }

namespace moon::workflows {

struct SSAOParameters : workflows::Parameters{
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

class SSAOGraphics : public Workflow
{
private:
    SSAOParameters& parameters;
    utils::Attachments frame;

    struct SSAO {
        const SSAOParameters& parameters;
        utils::Pipeline pipeline;
        utils::DescriptorSets descriptorSets;
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        SSAO(const SSAOParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
    } ssao;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) override;

public:
    SSAOGraphics(SSAOParameters& parameters);

    void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SSAO_H
