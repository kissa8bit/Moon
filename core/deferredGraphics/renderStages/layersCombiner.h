#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H

#include <memory>

#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>
#include <workflows/overlay.h>

#include "layerIndex.h"

namespace moon::deferredGraphics {

struct LayersCombinerAttachments{
    utils::Attachments color;
    utils::Attachments bloom;

    static inline uint32_t size() { return 2;}
    inline utils::Attachments* operator&(){ return &color;}
};

struct LayersCombinerParameters : interfaces::WorkflowParameters {
    struct{
        utils::AttachmentName color;
        utils::AttachmentName bloom;
        utils::AttachmentName air;      // of the first layer, missing if it is in the colour already
        utils::AttachmentName sslr;
        utils::AttachmentName ssao;
        utils::ImageName whiteTexture;
        utils::ImageName transparentTexture;
        // nobody reads them from this workflow on: its own images are made in their memory, as many as fit there
        std::vector<utils::AttachmentName> spent;
    }in;
    struct{
        utils::AttachmentName color;
        utils::AttachmentName bloom;
    }out;

    LayerIndex layersCount{ 1 };
    std::shared_ptr<workflows::OverlayGraphics> overlay;    // drawn over the layers, if there is one
};

class LayersCombiner : public interfaces::Workflow
{
private:
    LayersCombinerParameters& parameters;
    LayersCombinerAttachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct Combiner {
        const LayersCombinerParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        Combiner(const LayersCombinerParameters& parameters) : parameters(parameters){};
        void create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass);
    } combiner;

    void createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase);

public:
    LayersCombiner(LayersCombinerParameters& parameters);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H
