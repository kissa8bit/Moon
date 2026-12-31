#ifndef MOON_WORKFLOWS_BOUNDINGBOX_H
#define MOON_WORKFLOWS_BOUNDINGBOX_H

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct BoundingBoxParameters : interfaces::WorkflowParameters {
    struct{
        interfaces::Camera** camera{nullptr};
        utils::AttachmentName depth;
        utils::ImageName defaultDepthTexture;
    }in;
    struct{
        utils::AttachmentName boundingBox;
    }out;
};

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
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout objectDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout instanceDescriptorSetLayout;
        const interfaces::Objects* objects;

        BoundingBox(const BoundingBoxParameters& parameters, const interfaces::Objects* objects) : parameters(parameters), objects(objects) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer);
    }box;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);

public:
    BoundingBoxGraphics(BoundingBoxParameters& parameters, const interfaces::Objects* objects = nullptr);

    void create(utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BOUNDINGBOX_H
