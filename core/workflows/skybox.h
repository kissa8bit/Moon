#ifndef MOON_WORKFLOWS_SKYBOX_H
#define MOON_WORKFLOWS_SKYBOX_H

#include "workflow.h"

#include <interfaces/camera.h>
#include <interfaces/medium.h>
#include <interfaces/object.h>

namespace moon::workflows {

struct SkyboxAttachments
{
    utils::Attachments color;
    utils::Attachments bloom;

    inline uint32_t size() const{
        return 2;
    }
    inline utils::Attachments* operator&(){
        return &color;
    }
};

struct SkyboxParameters : workflows::Parameters {
    struct{
        interfaces::Camera** camera{nullptr};
        interfaces::Medium** medium{nullptr};
    }in;
    struct{
        utils::AttachmentName baseColor;
        utils::AttachmentName bloom;
    }out;
};

class SkyboxGraphics : public Workflow
{
private:
    SkyboxParameters& parameters;
    SkyboxAttachments frame;

    struct Skybox {
        const SkyboxParameters& parameters;
        utils::Pipeline pipeline;
        utils::vkDefault::DescriptorSetLayout cameraDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout objectDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout mediumDescriptorSetLayout;
        const interfaces::Objects* objects{nullptr};

        Skybox(const SkyboxParameters& parameters, const interfaces::Objects* objects) : parameters(parameters), objects(objects) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
    }skybox;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) override;

public:
    SkyboxGraphics(SkyboxParameters& parameters, const interfaces::Objects* object = nullptr);

    void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase&) override{};
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SKYBOX_H
