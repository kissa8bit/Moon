#ifndef MOON_WORKFLOWS_SHADOW_H
#define MOON_WORKFLOWS_SHADOW_H

#include <interfaces/camera.h>
#include <interfaces/light.h>
#include <interfaces/object.h>
#include <interfaces/objectShaders.h>
#include <interfaces/workflow.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>

namespace moon::workflows {

struct ShadowGraphicsParameters : interfaces::WorkflowParameters {
    struct {
        interfaces::Camera** cullingCamera{ nullptr };
    } in;
};

class ShadowGraphics : public interfaces::Workflow
{
private:
    ShadowGraphicsParameters& parameters;
    utils::RenderPass renderPass;
    std::unordered_map<const interfaces::Light*, utils::Framebuffers> framebuffersMap;   // one pass for all of them

    struct Shadow {
        const ShadowGraphicsParameters& parameters;
        const interfaces::Objects* objects{ nullptr };
        interfaces::DepthMaps* depthMaps{ nullptr };

        interfaces::ObjectPipelines             pipelines;
        utils::vkDefault::DescriptorSetLayout   lightDescriptorSetLayout;   // before the pipelines

        Shadow(const ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, interfaces::DepthMaps* depthMaps)
            : parameters(parameters), objects(objects), depthMaps(depthMaps) {};
        // the pipeline of the type and the one of its outlined objects
        void create(interfaces::ObjectType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        // the pipelines of the kinds of the custom objects in the list, those not made yet
        void createCustoms(VkDevice device, const utils::RenderPass& renderPass);

    private:
        utils::Pipeline createPipeline(const interfaces::ObjectShaders& shaders, VkCullModeFlags cullMode, VkDevice device, const utils::RenderPass& renderPass) const;
    }shadow;

    void render(const utils::FrameCommandBuffer& commandBuffer, const interfaces::Light* lightSource, const utils::Framebuffers& framebuffers);
    void updateFramebuffers();
    void createDescriptors();
    void createPipelines();

public:
    ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects = nullptr, interfaces::DepthMaps* depthMaps = nullptr);

    void create(utils::AttachmentsDatabase&) override;
    void updateDescriptors(const utils::AttachmentsDatabase&) override{};
    // the pipelines of the new custom objects and the framebuffers of the new lights
    void updateScene() override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SHADOW_H
