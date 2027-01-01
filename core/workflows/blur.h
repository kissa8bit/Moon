#ifndef MOON_WORKFLOWS_BLUR_H
#define MOON_WORKFLOWS_BLUR_H

#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct GaussianBlurParameters : interfaces::WorkflowParameters {
    struct{
        utils::AttachmentName color;
        utils::AttachmentName depth;
        // nobody reads them from this workflow on: its own images are made in their memory, as many as fit there
        std::vector<utils::AttachmentName> spent;
    }in;
    struct{
        utils::AttachmentName blur;
    }out;
    float blurDepth{ 1.0f };
};

// Along x and then along y: two passes into two images, both of one kind.
class GaussianBlur : public interfaces::Workflow
{
private:
    GaussianBlurParameters& parameters;
    utils::Attachments bufferAttachment;        // blurred along x, the pass along y reads it
    utils::Framebuffers bufferFramebuffers;     // of the same pass
    utils::Attachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct Blur {
        const GaussianBlurParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        Blur(const GaussianBlurParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass);
        void draw(const utils::FrameCommandBuffer& commandBuffer) const;
    };
    Blur xblur;
    Blur yblur;

    void createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase);

public:
    GaussianBlur(GaussianBlurParameters& parameters);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BLUR_H
