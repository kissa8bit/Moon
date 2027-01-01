#ifndef MOON_WORKFLOWS_SSLR_H
#define MOON_WORKFLOWS_SSLR_H

#include <interfaces/sceneSets.h>
#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct SSLRParameters : interfaces::WorkflowParameters{
    struct{
        const interfaces::SceneSets* scene{nullptr};
        utils::AttachmentName normal;
        utils::AttachmentName depth;
        utils::AttachmentName color;
    }in;
    struct{
        utils::AttachmentName sslr;
    }out;
};

class SSLRGraphics : public interfaces::Workflow
{
private:
    SSLRParameters& parameters;
    utils::Attachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct SSLR {
        const SSLRParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        SSLR(const SSLRParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass);
    } sslr;

    void createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase);

public:
    SSLRGraphics(SSLRParameters& parameters);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SSLR_H
