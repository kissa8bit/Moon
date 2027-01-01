#ifndef MOON_WORKFLOWS_BOUNDINGBOX_H
#define MOON_WORKFLOWS_BOUNDINGBOX_H

#include <interfaces/object.h>
#include <interfaces/sceneSets.h>
#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct BoundingBoxParameters : interfaces::WorkflowParameters {
    struct{
        const interfaces::SceneSets* scene{nullptr};
        utils::AttachmentName depth;
        utils::ImageName defaultDepthTexture;
    }in;
    struct{
        utils::AttachmentName boundingBox;
    }out;
};

// The boxes of the objects are in its commands: while it is enabled they are to be recorded for each frame.
class BoundingBoxGraphics : public interfaces::Workflow
{
private:
    BoundingBoxParameters& parameters;
    utils::Attachments frame;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

    struct BoundingBox {
        const BoundingBoxParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        const interfaces::Objects* objects;

        BoundingBox(const BoundingBoxParameters& parameters, const interfaces::Objects* objects) : parameters(parameters), objects(objects) {};
        void create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer);
    }box;

    void createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase);

public:
    BoundingBoxGraphics(BoundingBoxParameters& parameters, const interfaces::Objects* objects = nullptr);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BOUNDINGBOX_H
