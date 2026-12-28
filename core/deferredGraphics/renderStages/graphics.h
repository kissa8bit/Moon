#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H

#include <filesystem>
#include <unordered_map>

#include <workflows/workflow.h>

#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/objectShaders.h>
#include <interfaces/light.h>
#include <interfaces/medium.h>

#include "deferredAttachments.h"
#include "layerIndex.h"

namespace moon::deferredGraphics {

struct GraphicsParameters : workflows::Parameters {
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
        utils::AttachmentName normal;
        utils::AttachmentName color;
        utils::AttachmentName emission;
        utils::AttachmentName depth;
    }out;

    float minAmbientFactor{ 0.1f };
    bool disableFaceCulling{ false };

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

class Graphics : public workflows::Workflow
{
private:
    GraphicsParameters& parameters;
    DeferredAttachments deferredAttachments;
    LayerIndex layerIndex{ 0 };

    struct Base {
        const GraphicsParameters& parameters;
        LayerIndex layerIndex{ 0 };
        const interfaces::Objects* objects{ nullptr };

        interfaces::ObjectPipelines             pipelines;
        utils::vkDefault::DescriptorSetLayout   cameraDescriptorSetLayout;  // set 0
        utils::vkDefault::DescriptorSetLayout   descriptorSetLayout;        // set 1, see shaders/base/gbuffer.glsl
        utils::vkDefault::DescriptorPool        descriptorPool;
        utils::vkDefault::DescriptorSets        descriptorSets;

        Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects);

        void createDescriptors(VkDevice device);
        // the pipeline of the type and the one of its outlined objects
        void create(interfaces::ObjectType type, const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass);
        // the pipelines of the kinds of the custom objects in the list, those not made yet
        void createCustoms(VkDevice device, VkRenderPass renderPass);
        void update(VkDevice device, const utils::AttachmentsDatabase& aDatabase);
        void render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffers) const;

    private:
        interfaces::PipelineDesc createPipeline(
            const interfaces::ObjectShaders& shaders, 
            const VkPipelineDepthStencilStateCreateInfo& depthStencil,
            VkDevice device, 
            VkRenderPass renderPass
        ) const;
    } base;

    struct OutliningExtension {
        const Base&     parent;

        interfaces::ObjectPipelines pipelines;

        OutliningExtension(const Base& parent);

        void create(interfaces::ObjectType type, const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass);
        void render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffers) const;
    } outlining;

    struct Lighting {
        const GraphicsParameters& parameters;
        LayerIndex layerIndex{ 0 };
        const interfaces::Lights* lightSources{ nullptr };
        const interfaces::DepthMaps* depthMaps{ nullptr };

        struct PipelineDesc {
            utils::vkDefault::DescriptorSetLayout descriptorSetLayout;
            utils::vkDefault::PipelineLayout pipelineLayout;
            utils::vkDefault::Pipeline pipeline;
        };
        using PipelineDescs = std::unordered_map<interfaces::LightType, PipelineDesc, interfaces::LightType::Hasher>;

        // those of Scattering::simple light the air too; the traced one is another pass, here it is as off
        std::unordered_map<interfaces::Scattering, PipelineDescs> pipelineDescs;
        utils::vkDefault::DescriptorSetLayout       cameraDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout       descriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout       shadowDescriptorSetLayout;
        utils::vkDefault::DescriptorSetLayout       mediumDescriptorSetLayout;
        utils::vkDefault::DescriptorPool            descriptorPool;
        utils::vkDefault::DescriptorSets            descriptorSets;

        Lighting(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Lights* lightSources, const interfaces::DepthMaps* depthMaps);
        void createPipeline(interfaces::LightType type, interfaces::Scattering scattering, const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass);

        void createDescriptors(VkDevice device);
        void create(VkDevice device, VkRenderPass renderPass);
        void update(VkDevice device, const utils::AttachmentsDatabase& aDatabase);
        void render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) const;
    } lighting;

    struct AmbientLighting {
        const Lighting& parent;

        utils::vkDefault::PipelineLayout  pipelineLayout;
        utils::vkDefault::Pipeline        pipeline;

        AmbientLighting(const Lighting& parent);

        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass);
        void render(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffers) const;
    } ambientLighting;

    void createAttachments(utils::AttachmentsDatabase& aDatabase);
    void createRenderPass();
    void createFramebuffers();
    void createDescriptors();
    void createPipelines();

    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;

public:
    Graphics(GraphicsParameters& parameters,
             LayerIndex layerIndex,
             const interfaces::Objects* object = nullptr,
             const interfaces::Lights* lightSources = nullptr,
             const interfaces::DepthMaps* depthMaps = nullptr);

    void create(const utils::vkDefault::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    // makes the pipelines of the new custom objects too
    void requestUpdate() override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_GRAPHICS_H
