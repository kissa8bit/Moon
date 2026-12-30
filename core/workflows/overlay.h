#ifndef MOON_WORKFLOWS_OVERLAY_H
#define MOON_WORKFLOWS_OVERLAY_H

#include <vector>

#include <interfaces/camera.h>
#include <interfaces/objectShaders.h>
#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/device.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct OverlayParameters : interfaces::WorkflowParameters {
    struct {
        const utils::PhysicalDevice* device{ nullptr };     // for what an overlay makes itself: buffers, objects
        interfaces::Camera** camera{ nullptr };
        utils::AttachmentName depth;            // of the scene: what is closer hides the overlay
        utils::ImageName defaultDepthTexture;   // used without the scene, white - nothing is hidden
    } in;
};

// The overlay of the application, its own heir of this class given to deferredGraphics::DeferredGraphics::bind: it draws
// something laid over the lit frame, by itself and without the lights of the scene, with its own pipelines into the two
// images of the frame: the colour it shows and the glow for the bloom. Both are premultiplied, the alpha is how much of the
// frame is covered. It has no pass of its own, it is drawn at the end of that where the frame is put together, before the
// bloom (see deferredGraphics::LayersCombiner). The depth of the scene is tested in the shaders, see
// shaders/__methods__/overlayOutput.glsl.
class OverlayGraphics {
protected:
    const OverlayParameters* parameters{ nullptr };
    VkDevice device{ VK_NULL_HANDLE };

    utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;    // set 0
    utils::PassDescriptorSets descriptorSets;                           // set 1: the depth of the scene at 0, then the images of reads()

    // with the drawing shaders, they write by shaders/__methods__/overlayOutput.glsl; their own sets are from 2 on
    utils::Pipeline createPipeline(const interfaces::ObjectShaders& shaders) const;
    // the sets 0 and 1 of the frame
    utils::DescriptorSets passDescriptorSets(const utils::FrameCommandBuffer& commandBuffer) const;

    // the pipelines and the rest of what the overlay needs; called again by every reset of the graphics
    virtual void createPipelines() = 0;

private:
    const utils::RenderPass* renderPass{ nullptr };

    void createDescriptors();

public:
    virtual ~OverlayGraphics() = default;

    void setParameters(const OverlayParameters* overlayParameters) { parameters = overlayParameters; }

    // The images of the scene the shaders read besides its depth, by their names in the database, at the bindings of
    // set 1 from 1 on. The G-buffer keeps only what somebody reads, so what is not told here is lost.
    virtual std::vector<utils::AttachmentName> reads() const { return {}; }

    // the pass it is drawn in, that has to live as long
    void create(VkDevice device, const utils::RenderPass& renderPass);
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase);

    // enabled and with a camera: otherwise neither prepare nor draw is called
    bool isShown() const;
    // before the render pass: the place to copy into the buffers of the frame
    virtual void prepare(const utils::FrameCommandBuffer& commandBuffer) {}
    // inside it, binds the pipelines and the sets itself
    virtual void draw(const utils::FrameCommandBuffer& commandBuffer) = 0;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_OVERLAY_H
