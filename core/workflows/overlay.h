#ifndef MOON_WORKFLOWS_OVERLAY_H
#define MOON_WORKFLOWS_OVERLAY_H

#include <vector>

#include "workflow.h"

#include <interfaces/camera.h>
#include <utils/device.h>

namespace moon::workflows {

struct OverlayAttachments {
    utils::Attachments color;
    utils::Attachments bloom;

    inline uint32_t size() const { return 2; }
    inline utils::Attachments* operator&() { return &color; }
};

struct OverlayParameters : workflows::Parameters {
    struct {
        const utils::PhysicalDevice* device{ nullptr };     // for what an overlay makes itself: buffers, objects
        interfaces::Camera** camera{ nullptr };
        utils::AttachmentName depth;            // of the scene: what is closer hides the overlay
        utils::ImageName defaultDepthTexture;   // used without the scene, white - nothing is hidden
    } in;
    struct {
        utils::AttachmentName color;            // what the frame shows
        utils::AttachmentName bloom;            // what the bloom spreads
    } out;
};

// The overlay of the application, its own heir of this class given to deferredGraphics::DeferredGraphics::bind: it draws
// something laid over the lit frame, by itself and without the lights of the scene, with its own pipelines into two
// images: the colour shown in the frame and the glow for the bloom. Both are premultiplied, the alpha is how
// much of the frame is covered; they are laid over the frame before the bloom (see
// deferredGraphics::LayersCombiner). The depth of the scene is tested in the shaders, see
// shaders/__methods__/overlayOutput.glsl.
class OverlayGraphics : public Workflow {
protected:
    const OverlayParameters* parameters{ nullptr };
    OverlayAttachments frame;

    utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;    // set 0
    utils::vkDefault::DescriptorSetLayout descriptorSetLayout;          // set 1: the depth of the scene at 0, then the images of reads()
    utils::vkDefault::DescriptorPool descriptorPool;
    utils::vkDefault::DescriptorSets descriptorSets;

    // with the drawing shaders, they write by shaders/__methods__/overlayOutput.glsl; their own sets are from 2 on
    interfaces::PipelineDesc createPipeline(const interfaces::ObjectShaders& shaders) const;
    // the sets 0 and 1 of the frame
    utils::vkDefault::DescriptorSets passDescriptorSets(utils::ResourceIndex resourceIndex) const;

    // the pipelines and the rest of what the overlay needs; called again by every reset of the graphics
    virtual void createPipelines() = 0;
    // before the render pass: the place to copy into the buffers of the frame
    virtual void prepare(VkCommandBuffer, utils::ResourceIndex) {}
    // binds the pipelines and the sets itself; as prepare, only when enabled and with a camera
    virtual void draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) = 0;

    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

private:
    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createFramebuffers();
    void createDescriptors();

public:
    void setParameters(const OverlayParameters* overlayParameters) { parameters = overlayParameters; }

    // The images of the scene the shaders read besides its depth, by their names in the database, at the bindings of
    // set 1 from 1 on. The G-buffer keeps only what somebody reads, so what is not told here is lost.
    virtual std::vector<utils::AttachmentName> reads() const { return {}; }

    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_OVERLAY_H
