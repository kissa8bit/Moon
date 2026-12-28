#ifndef MOON_WORKFLOWS_SHADOW_H
#define MOON_WORKFLOWS_SHADOW_H

#include "workflow.h"

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/light.h>

namespace moon::workflows {

struct ShadowGraphicsParameters : workflows::Parameters {
    struct {
        interfaces::Camera** cullingCamera{ nullptr };
    } in;
};

class ShadowGraphics : public Workflow
{
private:
    ShadowGraphicsParameters& parameters;
    std::unordered_map<const interfaces::Light*, utils::Framebuffers> framebuffersMap;   // one pass for all of them

    struct Shadow : public Workbody{
        const ShadowGraphicsParameters& parameters;
        const interfaces::Objects* objects{ nullptr };
        interfaces::DepthMaps* depthMaps{ nullptr };

        interfaces::ObjectPipelines             pipelines;
        utils::vkDefault::DescriptorSetLayout   lightDescriptorSetLayout;   // before the pipelines

        Shadow(const ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, interfaces::DepthMaps* depthMaps)
            : parameters(parameters), objects(objects), depthMaps(depthMaps) {};
        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) override {};
        // the pipeline of the type and the one of its outlined objects
        void create(interfaces::ObjectType type, const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass);
        // the pipelines of the kinds of the custom objects in the list, those not made yet
        void createCustoms(VkDevice device, VkRenderPass renderPass);

    private:
        interfaces::PipelineDesc createPipeline(const interfaces::ObjectShaders& shaders, VkCullModeFlags cullMode, VkDevice device, VkRenderPass renderPass) const;
    }shadow;

    void render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer, const interfaces::Light* lightSource, const utils::Framebuffers& framebuffers);
    void createRenderPass();
    void updateFramebuffers();
    void createDescriptors();
    void createPipelines();
    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

public:
    ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects = nullptr, interfaces::DepthMaps* depthMaps = nullptr);

    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase&) override;
    // makes the pipelines of the new custom objects and the framebuffers of the new lights too
    void requestUpdate() override;
    void updateDescriptors(const utils::AttachmentsDatabase&) override{};
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SHADOW_H
