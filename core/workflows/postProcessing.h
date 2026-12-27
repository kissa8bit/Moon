#ifndef MOON_WORKFLOWS_POSTPROCESSING_H
#define MOON_WORKFLOWS_POSTPROCESSING_H

#include "workflow.h"

namespace moon::workflows {

// The curve which fits the high dynamic range of the frame into the range of the screen.
// The values must match TONE_MAPPING_* in shaders/postProcessing/postProcessing.frag.
enum class ToneMapping : uint32_t {
    none,   // values above one are clipped
    aces,   // filmic curve, fitted to ACES by K. Narkowicz; per channel: the bright colours drift towards yellow
    agx,    // AgX by T. Sobotka, the polynomial fit: the bright colours keep their hue going to white
    agxPunchy,  // AgX with more contrast and saturation
};

struct PostProcessingParameters : workflows::Parameters{
    ToneMapping toneMapping{ ToneMapping::none };
    float exposure{ 1.0f };     // scales the frame before the curve, unused without tone mapping

    struct{
        utils::AttachmentName baseColor;
        utils::AttachmentName blur;
        utils::AttachmentName bloom;
        utils::AttachmentName boundingBox;
    }in;
    struct{
        utils::AttachmentName postProcessing;
    }out;
};

class PostProcessingGraphics : public Workflow
{
private:
    PostProcessingParameters& parameters;
    utils::Attachments frame;

    struct PostProcessing : public Workbody{
        const PostProcessingParameters& parameters;
        PostProcessing(const PostProcessingParameters& parameters) : parameters(parameters) {};
        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) override;
    } postProcessing;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createFramebuffers();
    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

public:
    PostProcessingGraphics(PostProcessingParameters& parameters);

    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_POSTPROCESSING_H
