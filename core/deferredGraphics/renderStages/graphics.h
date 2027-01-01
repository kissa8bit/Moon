#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H

#include <filesystem>
#include <unordered_map>

#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>
#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/objectShaders.h>
#include <interfaces/light.h>
#include <interfaces/sceneSets.h>
#include <interfaces/workflow.h>

#include "deferredAttachments.h"
#include "layerIndex.h"

namespace moon::deferredGraphics {

struct GraphicsParameters : interfaces::WorkflowParameters {
    struct{
        const interfaces::SceneSets* scene{nullptr};
        interfaces::Camera** cullingCamera{nullptr};
        utils::ImageName emptyCubeTexture;     // for samplerCubeMap of the base pass, nothing writes it yet
    }in;
    struct{
        utils::AttachmentName image;
        utils::AttachmentName bloom;
        utils::AttachmentName air;
        utils::AttachmentName normal;
        utils::AttachmentName color;
        utils::AttachmentName depth;
    }out;

    float minAmbientFactor{ 0.1f };
    int32_t scatteringSteps{ 50 };      // of Scattering::traced
    bool disableFaceCulling{ false };

    // The light of the air goes into an image of its own, of layer 0 only, and the lit one has the surfaces alone: for what
    // is laid over the surfaces or reflects them. Otherwise it is added right to the lit image, which costs nothing.
    bool separateAir{ false };

    // Which images of the G-buffer of layer 0 other workflows read after its render pass, see
    // DeferredGraphics::createGraphicsPasses. A layer also keeps its depth and colour for the next one.
    // The others are not stored: the lighting reads them inside the pass, from the tile memory of mobile GPUs.
    struct {
        bool normal{ true };
        bool color{ true };
        bool depth{ true };
    } readAfterPass;
    uint32_t layersCount{ 1 };
};

class Graphics : public interfaces::Workflow
{
private:
    GraphicsParameters& parameters;
    DeferredAttachments deferredAttachments;
    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;
    LayerIndex layerIndex{ 0 };

    struct Base {
        const GraphicsParameters& parameters;
        LayerIndex layerIndex{ 0 };
        const interfaces::Objects* objects{ nullptr };

        interfaces::ObjectPipelines pipelines;
        interfaces::ObjectPipelines outlinedPipelines;  // they mark where the outline is not to be
        utils::PassDescriptorSets descriptorSets;   // set 1, see shaders/interfaces/gbufferOutput.glsl; set 0 is that of the scene

        Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects);

        void createDescriptors(const utils::Device& device);
        // of the kinds of the objects in the list, those not made yet
        void createPipelines(const utils::Device& device, const utils::RenderPass& renderPass);
        void update(const utils::AttachmentsDatabase& aDatabase);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;

    private:
        utils::PipelineDescription describe(const interfaces::ObjectShaders& shaders) const;
    } base;

    struct OutliningExtension {
        const Base&     parent;

        interfaces::ObjectPipelines pipelines;

        OutliningExtension(const Base& parent);

        void createPipelines(const utils::Device& device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;

    private:
        utils::Pipeline createPipeline(const interfaces::ObjectShaders& shaders, const utils::Device& device, const utils::RenderPass& renderPass) const;
    } outlining;

    struct Lighting {
        const GraphicsParameters& parameters;
        LayerIndex layerIndex{ 0 };
        const interfaces::Lights* lightSources{ nullptr };

        // of the kinds of the lights it has met, for each way of theirs to scatter in the air
        std::unordered_map<const interfaces::LightShaders*, std::unordered_map<interfaces::Scattering, utils::Pipeline>> pipelines;
        utils::PassDescriptorSets descriptorSets;   // set 1, the G-buffer; set 2 is that of the light

        Lighting(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Lights* lightSources);
        bool separateAir() const;
        // of the passes which only add the light: not the bloom, see lightingPipelines.cpp
        utils::Blends blends() const;

        void createDescriptors(const utils::Device& device);
        // of the kinds of the lights in the list, those not made yet
        void createPipelines(const utils::Device& device, const utils::RenderPass& renderPass);
        void update(const utils::AttachmentsDatabase& aDatabase);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;

    private:
        utils::Pipeline createPipeline(const utils::ShaderNames& shaderNames, interfaces::Scattering scattering, const utils::Device& device, const utils::RenderPass& renderPass) const;
        const utils::Pipeline& pipelineOf(const interfaces::Light& light) const;
    } lighting;

    struct AmbientLighting {
        const Lighting& parent;

        utils::Pipeline pipeline;

        AmbientLighting(const Lighting& parent);

        void create(const utils::ShaderNames& shadersNames, const utils::Device& device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;
    } ambientLighting;

    // The objects of the sky, one over another: each is seen where nothing is drawn and lights the air everywhere.
    struct Sky {
        const Lighting& parent;
        const interfaces::Objects* objects{ nullptr };

        interfaces::ObjectPipelines pipelines;

        Sky(const Lighting& parent, const interfaces::Objects* objects);

        // of the kinds of the objects in the list, those not made yet
        void createPipelines(const utils::Device& device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;

    private:
        utils::Pipeline createPipeline(const interfaces::ObjectShaders& shaders, const utils::Device& device, const utils::RenderPass& renderPass) const;
    } sky;

    void createAttachments(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase);
    void createRenderPass(const utils::Device& device);
    void createDescriptors(const utils::Device& device);
    void createPipelines(const utils::Device& device);

public:
    Graphics(GraphicsParameters& parameters,
             LayerIndex layerIndex,
             const interfaces::Objects* object = nullptr,
             const interfaces::Lights* lightSources = nullptr);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    // the pipelines of the new objects and lights
    void updateScene(const utils::Device& device) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
