#ifndef MOON_WORKFLOWS_BLUR_H
#define MOON_WORKFLOWS_BLUR_H

#include "workflow.h"

namespace moon::workflows {

struct GaussianBlurParameters : workflows::Parameters {
    struct{
        utils::AttachmentName color;
        utils::AttachmentName depth;
    }in;
    struct{
        utils::AttachmentName blur;
    }out;
    float blurDepth{ 1.0f };
};

// Along x and then along y: two passes into two images, both of one kind.
class GaussianBlur : public Workflow
{
private:
    GaussianBlurParameters& parameters;
    utils::Attachments bufferAttachment;        // blurred along x, the pass along y reads it
    utils::Framebuffers bufferFramebuffers;
    utils::Attachments frame;

    struct Blur {
        const GaussianBlurParameters& parameters;
        utils::Pipeline pipeline;
        utils::DescriptorSets descriptorSets;
        Blur(const GaussianBlurParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void draw(const utils::FrameCommandBuffer& commandBuffer) const;
    };
    Blur xblur;
    Blur yblur;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) override;

public:
    GaussianBlur(GaussianBlurParameters& parameters);

    void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BLUR_H
