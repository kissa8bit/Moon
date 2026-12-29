#ifndef MOON_WORKFLOWS_SSLR_H
#define MOON_WORKFLOWS_SSLR_H

#include "workflow.h"

namespace moon::interfaces { class Camera; }

namespace moon::workflows {

struct SSLRParameters : workflows::Parameters{
    struct{
        interfaces::Camera** camera{nullptr};
        utils::AttachmentName normal;
        utils::AttachmentName depth;
        utils::AttachmentName color;
    }in;
    struct{
        utils::AttachmentName sslr;
    }out;
};

class SSLRGraphics : public Workflow
{
private:
    SSLRParameters& parameters;
    utils::Attachments frame;

    struct SSLR {
        const SSLRParameters& parameters;
        utils::Pipeline pipeline;
        utils::DescriptorSets descriptorSets;
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        SSLR(const SSLRParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
    } sslr;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) override;

public:
    SSLRGraphics(SSLRParameters& parameters);

    void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SSLR_H
