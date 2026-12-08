#ifndef MOON_WORKFLOWS_OVERLAY_H
#define MOON_WORKFLOWS_OVERLAY_H

#include <vector>

#include "workflow.h"

#include <interfaces/camera.h>

namespace moon::workflows {

struct OverlayAttachments {
    utils::Attachments color;
    utils::Attachments bloom;

    inline uint32_t size() const { return 2; }
    inline utils::Attachments* operator&() { return &color; }
};

struct OverlayParameters : workflows::Parameters {
    struct {
        interfaces::Camera** camera{ nullptr };
        utils::AttachmentName depth;            // of the scene: what is closer hides the overlay
        utils::ImageName defaultDepthTexture;   // used without the scene, white - nothing is hidden
    } in;
    struct {
        utils::AttachmentName color;            // what the frame shows
        utils::AttachmentName bloom;            // what the bloom spreads
    } out;
};

// The common part of the workflows which draw something laid over the lit frame, by itself and without the
// lights of the scene (SymbolsGraphics, GlowGraphics). Each draws with its own pipeline into its own two
// images: the colour shown in the frame and the glow for the bloom. Both are premultiplied, the alpha is how
// much of the frame is covered; they are laid over the frame before the bloom (see
// deferredGraphics::LayersCombiner). The depth of the scene is tested in the shaders, see
// shaders/__methods__/overlayOutput.glsl.
class OverlayGraphics : public Workflow {
protected:
    OverlayParameters& parameters;
    OverlayAttachments frame;

    utils::vkDefault::PipelineLayout pipelineLayout;
    utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;    // set 0
    utils::vkDefault::DescriptorSetLayout descriptorSetLayout;          // set 1: the depth of the scene at 0, then what the workflow adds
    utils::vkDefault::DescriptorPool descriptorPool;
    utils::vkDefault::DescriptorSets descriptorSets;
    utils::vkDefault::Pipeline pipeline;

    OverlayGraphics(OverlayParameters& parameters);

    // The pipeline of the given shaders. Set 1 gets the depth of the scene at binding 0 and then the given
    // bindings, the given layouts are the sets from 2 on.
    void createPipeline(const ShaderNames& shaderNames, const std::vector<VkDescriptorSetLayoutBinding>& moreBindings = {},
                        const std::vector<VkDescriptorSetLayout>& moreSetLayouts = {});
    // the pipeline and the rest of what the workflow needs, called once
    virtual void createPipelines() = 0;
    // with the pipeline and the sets 0 and 1 bound, only when enabled and with a camera
    virtual void draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) = 0;

    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

private:
    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createFramebuffers();

public:
    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::BuffersDatabase& bDatabase, const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_OVERLAY_H
