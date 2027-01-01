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
        const interfaces::DepthMaps* depthMaps{ nullptr };

        interfaces::ObjectPipelines pipelines;

        Shadow(const ShadowGraphicsParameters& parameters, const interfaces::Objects* objects, const interfaces::DepthMaps* depthMaps)
            : parameters(parameters), objects(objects), depthMaps(depthMaps) {};
        // of the kinds of the objects in the list, those not made yet
        void createPipelines(const utils::Device& device, const utils::RenderPass& renderPass);

    private:
        utils::Pipeline createPipeline(const interfaces::ObjectShaders& shaders, const utils::Device& device, const utils::RenderPass& renderPass) const;
    }shadow;

    void render(const utils::FrameCommandBuffer& commandBuffer, const interfaces::Light* lightSource, const utils::Framebuffers& framebuffers);
    void updateFramebuffers(const utils::Device& device);

public:
    ShadowGraphics(ShadowGraphicsParameters& parameters, const interfaces::Objects* objects = nullptr, const interfaces::DepthMaps* depthMaps = nullptr);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase&) override;
    void updateDescriptors(const utils::AttachmentsDatabase&) override{};
    // the pipelines of the new objects and the framebuffers of the new lights
    void updateScene(const utils::Device& device) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SHADOW_H
