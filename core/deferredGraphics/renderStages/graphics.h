#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H

#include <filesystem>
#include <unordered_map>

#include <utils/descriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>
#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/objectShaders.h>
#include <interfaces/light.h>
#include <interfaces/medium.h>
#include <interfaces/workflow.h>

#include "deferredAttachments.h"
#include "layerIndex.h"

namespace moon::deferredGraphics {

struct GraphicsParameters : interfaces::WorkflowParameters {
    struct{
        interfaces::Camera** camera{nullptr};
        interfaces::Camera** cullingCamera{nullptr};
        interfaces::Medium** medium{nullptr};
		const interfaces::Light* nullDepthMapKey = nullptr;
        utils::ImageName emptyCubeTexture;     // for samplerCubeMap of the base pass, nothing writes it yet
    }in;
    struct{
        utils::AttachmentName image;
        utils::AttachmentName bloom;
        utils::AttachmentName air;
        utils::AttachmentName normal;
        utils::AttachmentName color;
        utils::AttachmentName emission;
        utils::AttachmentName depth;
    }out;

    float minAmbientFactor{ 0.1f };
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
        bool emission{ true };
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

        interfaces::ObjectPipelines             pipelines;
        utils::vkDefault::DescriptorSetLayout   cameraDescriptorSetLayout;  // set 0
        utils::DescriptorSets                   descriptorSets;             // set 1, see shaders/base/gbuffer.glsl

        Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects);

        void createDescriptors(VkDevice device);
        // the pipeline of the type and the one of its outlined objects
        void create(interfaces::ObjectType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        // the pipelines of the kinds of the custom objects in the list, those not made yet
        void createCustoms(VkDevice device, const utils::RenderPass& renderPass);
        void update(VkDevice device, const utils::AttachmentsDatabase& aDatabase);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;

    private:
        utils::Pipeline createPipeline(
            const interfaces::ObjectShaders& shaders, 
            const VkPipelineDepthStencilStateCreateInfo& depthStencil,
            VkDevice device, 
            const utils::RenderPass& renderPass
        ) const;
    } base;

    struct OutliningExtension {
        const Base&     parent;

        interfaces::ObjectPipelines pipelines;

        OutliningExtension(const Base& parent);

        void create(interfaces::ObjectType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;
    } outlining;

    struct Lighting {
        const GraphicsParameters& parameters;
        LayerIndex layerIndex{ 0 };
        const interfaces::Lights* lightSources{ nullptr };
        const interfaces::DepthMaps* depthMaps{ nullptr };

        using LightPipelines = std::unordered_map<interfaces::LightType, utils::Pipeline, interfaces::LightType::Hasher>;

        // those of Scattering::simple light the air too; the traced one is another pass, here it is as off
        std::unordered_map<interfaces::Scattering, LightPipelines> pipelines;
        utils::vkDefault::DescriptorSetLayout       cameraDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout       shadowDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout       mediumDescriptorSetLayout;
        utils::DescriptorSets                       descriptorSets;

        Lighting(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Lights* lightSources, const interfaces::DepthMaps* depthMaps);
        bool separateAir() const;
        // of the passes which only add the light: not the bloom, see lightingPipelines.cpp
        std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachments() const;
        void createPipeline(interfaces::LightType type, interfaces::Scattering scattering, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);

        void createDescriptors(VkDevice device);
        void create(VkDevice device, const utils::RenderPass& renderPass);
        void update(VkDevice device, const utils::AttachmentsDatabase& aDatabase);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;
    } lighting;

    struct AmbientLighting {
        const Lighting& parent;

        utils::Pipeline pipeline;

        AmbientLighting(const Lighting& parent);

        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;
    } ambientLighting;

    // The objects of the sky, one over another: each is seen where nothing is drawn and lights the air everywhere.
    struct Skybox {
        const Lighting& parent;
        const interfaces::Objects* objects{ nullptr };

        utils::Pipeline pipeline;
        utils::vkDefault::DescriptorSetLayout objectDescriptorSetLayout;

        Skybox(const Lighting& parent, const interfaces::Objects* objects);

        void create(const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass);
        void render(const utils::FrameCommandBuffer& commandBuffer) const;
    } skybox;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createDescriptors();
    void createPipelines();

public:
    Graphics(GraphicsParameters& parameters,
             LayerIndex layerIndex,
             const interfaces::Objects* object = nullptr,
             const interfaces::Lights* lightSources = nullptr,
             const interfaces::DepthMaps* depthMaps = nullptr);

    void create(utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    // the pipelines of the new custom objects
    void updateScene() override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
