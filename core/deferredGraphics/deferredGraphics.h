#ifndef MOON_DEFERRED_GRAPHICS_DEFERREDGRAPHICS_H
#define MOON_DEFERRED_GRAPHICS_DEFERREDGRAPHICS_H

#include <memory>
#include <unordered_map>
#include <unordered_set>

#include <graphicsManager/graphicsInterface.h>

#include <math/linearAlgebra.h>

#include <interfaces/workflow.h>
#include <interfaces/camera.h>
#include <interfaces/object.h>
#include <interfaces/light.h>
#include <interfaces/medium.h>
#include <interfaces/model.h>
#include <implementations/medium.h>

#include <workflows/skybox.h>
#include <workflows/scattering.h>
#include <workflows/sslr.h>
#include <workflows/bloom.h>
#include <workflows/blur.h>
#include <workflows/boundingBox.h>
#include <workflows/ssao.h>
#include <workflows/selector.h>
#include <workflows/shadow.h>
#include <workflows/overlay.h>

#include <utils/pipelineNode.h>
#include <utils/recordedCommands.h>
#include <utils/cursor.h>
#include <utils/buffer.h>
#include <utils/types.h>

#include "renderStages/graphics.h"
#include "renderStages/layersCombiner.h"
#include "renderStages/postProcessing.h"

namespace moon::deferredGraphics {

struct WorkflowNameTag {};
struct ParameterNameTag {};

using WorkflowName = utils::Name<WorkflowNameTag>;
using ParameterName = utils::Name<ParameterNameTag>;

using WorkflowNames = std::unordered_set<WorkflowName>;
using WorkflowsMap = std::unordered_map<WorkflowName, std::shared_ptr<interfaces::Workflow>>;
using CommandsMap = std::unordered_map<WorkflowName, utils::RecordedCommands>;
using ParametersMap = std::unordered_map<ParameterName, interfaces::WorkflowParameters*>;

struct Names {
    static inline const utils::ImageName whiteTexture{ "white" };
    static inline const utils::ImageName blackTexture{ "black" };
    static inline const utils::ImageName transparentTexture{ "transparent" };
    static inline const utils::ImageName blackCubeTexture{ "blackCube" };
	static inline const interfaces::Light* nullDepthMapKey = nullptr;

    struct MainGraphics {
        static inline const WorkflowName name{ "MainGraphics" };
        static inline const ParameterName param{ "MainGraphics" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName image{ prefix + "image" };
        static inline const utils::AttachmentName bloom{ prefix + "bloom" };
        struct GBuffer {
            static inline const utils::AttachmentName prefix{ MainGraphics::prefix + "GBuffer." };
            static inline const utils::AttachmentName normal{ prefix + "normal" };
            static inline const utils::AttachmentName color{ prefix + "color" };
            static inline const utils::AttachmentName emission{ prefix + "emission" };
            static inline const utils::AttachmentName depth{ prefix + "depth" };
        };
    };

    struct LayersCombiner {
        static inline const WorkflowName name{ "LayersCombiner" };
        static inline const ParameterName param{ "LayersCombiner" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName color{ prefix + "color" };
        static inline const utils::AttachmentName bloom{ prefix + "bloom" };
    };

    struct Bloom {
        static inline const WorkflowName name{ "Bloom" };
        static inline const ParameterName param{ "Bloom" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    struct Blur {
        static inline const WorkflowName name{ "Blur" };
        static inline const ParameterName param{ "Blur" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    struct Skybox {
        static inline const WorkflowName name{ "Skybox" };
        static inline const ParameterName param{ "Skybox" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName color{ prefix + "color" };
        static inline const utils::AttachmentName bloom{ prefix + "bloom" };
    };

    struct SSLR {
        static inline const WorkflowName name{ "SSLR" };
        static inline const ParameterName param{ "SSLR" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    struct SSAO {
        static inline const WorkflowName name{ "SSAO" };
        static inline const ParameterName param{ "SSAO" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    struct Shadow {
        static inline const WorkflowName name{ "Shadow" };
        static inline const ParameterName param{ "Shadow" };
    };

    struct Scattering {
        static inline const WorkflowName name{ "Scattering" };
        static inline const ParameterName param{ "Scattering" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    struct BoundingBox {
        static inline const WorkflowName name{ "BoundingBox" };
        static inline const ParameterName param{ "BoundingBox" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };

    // the overlay of the application, see DeferredGraphics::bind
    struct Overlay {
        static inline const WorkflowName name{ "Overlay" };
        static inline const ParameterName param{ "Overlay" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName color{ prefix + "color" };
        static inline const utils::AttachmentName bloom{ prefix + "bloom" };
    };

    struct Selector {
        static inline const WorkflowName name{ "Selector" };
        static inline const ParameterName param{ "Selector" };
        static inline const utils::AttachmentName prefix{ name + "." };
        static inline const utils::AttachmentName output{ prefix + "output" };
    };
};

struct Parameters {
    std::filesystem::path       shadersPath;
    std::filesystem::path       workflowsShadersPath;
    math::vec2u                 extent{0};
    VkSampleCountFlagBits       MSAASamples{ VK_SAMPLE_COUNT_1_BIT };
    math::vec2u                 shadowsExtent{ 1024, 1024 };
    utils::Cursor*              cursor{ nullptr };
    interfaces::Camera*         cameraObject{ nullptr };
    interfaces::Camera*         cullingCamera{ nullptr };
    interfaces::Medium*         mediumObject{ nullptr };
    uint32_t                    layersCount{ 1 };
    bool                        disableFaceCulling{ false };
    WorkflowNames               workflowsToAllocate;

    struct {
        utils::DirtyValue<float>    bloomThreshold{ 1.0f };
        utils::DirtyValue<float>    blurDepth{ 0.0f };
        utils::DirtyValue<float>    minAmbientFactor{ 0.1f };
    } workflowsParameters;

    utils::DirtyValue<float>&   bloomThreshold() { return workflowsParameters.bloomThreshold; }
    utils::DirtyValue<float>&   minAmbientFactor() { return workflowsParameters.minAmbientFactor; }
    utils::DirtyValue<float>&   blurDepth() { return workflowsParameters.blurDepth; }
};

class DeferredGraphics: public graphicsManager::GraphicsInterface {
private:
    Parameters params;

    // only those of workflowsToAllocate, both by the same names
    WorkflowsMap workflows;
    CommandsMap commands;
    ParametersMap workflowsParameters;

    utils::CommandPool commandPool;
    utils::CommandBuffers copyCommandBuffers;
    utils::PipelineNodes nodes;

    utils::AttachmentsDatabase aDatabase;

    std::shared_ptr<workflows::OverlayGraphics> overlay;

    interfaces::Objects objects;
    interfaces::Lights lights;
    interfaces::DepthMaps depthMaps;
    utils::DepthMap nullDepthMap;
    utils::TextureMap emptyTextures;
    implementations::Medium emptyMedium;    // no air, while the application binds none

    GraphicsParameters graphicsParams;
    LayersCombinerParameters layersCombinerParams;
    workflows::SkyboxParameters skyboxParams;
    workflows::ScatteringParameters scatteringParams;
    workflows::SSLRParameters SSLRParams;
    workflows::BloomParameters bloomParams;
    workflows::GaussianBlurParameters blurParams;
    workflows::BoundingBoxParameters bbParams;
    workflows::SSAOParameters SSAOParams;
    workflows::SelectorParameters selectorParams;
    workflows::ShadowGraphicsParameters shadowGraphicsParameters;
    workflows::OverlayParameters overlayParams;

    PostProcessingParameters postProcessingParams;
    PostProcessing postProcessing;

    math::mat4 prevCullingViewProj{};

    void createGraphicsPasses();
    void createStages();
    void updateParameters();
    void warnOfSSAOInMedium() const;

    utils::Semaphores prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores) override;
    void drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const override;

public:
    DeferredGraphics(const Parameters& parameters);
    ~DeferredGraphics() override;

    void reset() override;

    bool getEnable(const ParameterName& name);
    DeferredGraphics& setEnable(const ParameterName& name, bool enable);
    DeferredGraphics& requestUpdate(const WorkflowName& name);
    DeferredGraphics& requestUpdate();

    Parameters& parameters();
    workflows::BloomParameters& bloomWorkflowParams();
    workflows::ScatteringParameters& scatteringWorkflowParams();
    workflows::SSAOParameters& ssaoWorkflowParams();
    PostProcessingParameters& postProcessingWorkflowParams();

    void create(interfaces::Model* pModel);

    void bind(interfaces::Camera* cameraObject);
    bool remove(interfaces::Camera* cameraObject);

    // With Names::SSAO, which goes over the light of the medium too, it is darker than it should be.
    void bind(interfaces::Medium* mediumObject);
    bool remove(interfaces::Medium* mediumObject);

    void bind(interfaces::Object* object);
    bool remove(interfaces::Object* object);

    // The one stage of the application itself, over the lit scene and under the bloom: it draws what it wants with what it
    // asks of the scene, see workflows::OverlayGraphics::reads. Before reset, null takes it away.
    void bind(std::shared_ptr<workflows::OverlayGraphics> overlay);

    void bind(interfaces::Light* lightSource);
    bool remove(interfaces::Light* lightSource);

    void bind(utils::Cursor* cursor);
    bool remove(utils::Cursor* cursor);
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_DEFERREDGRAPHICS_H
