#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H

#include <workflows/workflow.h>

#include <interfaces/camera.h>

#include "layerIndex.h"

namespace moon::deferredGraphics {

struct LayersCombinerAttachments{
    utils::Attachments color;
    utils::Attachments bloom;
    utils::Attachments blur;

    static inline uint32_t size() { return 3;}
    inline utils::Attachments* operator&(){ return &color;}
};

struct LayersCombinerParameters : workflows::Parameters {
    struct{
        interfaces::Camera** camera{nullptr};
        utils::AttachmentName color;
        utils::AttachmentName bloom;
        utils::AttachmentName depth;
        utils::AttachmentName skyboxColor;
        utils::AttachmentName skyboxBloom;
        utils::AttachmentName scattering;
        utils::AttachmentName sslr;
        utils::AttachmentName ssao;
        utils::ImageName defaultDepthTexture;
        utils::ImageName whiteTexture;
        utils::ImageName transparentTexture;
        // Laid over the frame before the bloom, the glows over the symbols, transparent if missing:
        // premultiplied colours, the alpha is how much of the frame they cover. See workflows::OverlayGraphics.
        utils::AttachmentName symbolsColor;
        utils::AttachmentName symbolsBloom;
        utils::AttachmentName glowColor;
        utils::AttachmentName glowBloom;
    }in;
    struct{
        utils::AttachmentName color;
        utils::AttachmentName bloom;
        utils::AttachmentName blur;
    }out;

    LayerIndex layersCount{ 1 };
    float bloomThreshold{ 1.0f };
};

class LayersCombiner : public workflows::Workflow
{
private:
    LayersCombinerParameters& parameters;
    LayersCombinerAttachments frame;

    struct Combiner : public workflows::Workbody {
        const LayersCombinerParameters& parameters;
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        Combiner(const LayersCombinerParameters& parameters) : parameters(parameters){};
        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) override;
    } combiner;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createFramebuffers();

    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

public:
    LayersCombiner(LayersCombinerParameters& parameters);

    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::BuffersDatabase& bDatabase, const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_LAYERSCOMBINER_H
