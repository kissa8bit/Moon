#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_POST_PROCESSING_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_POST_PROCESSING_H

#include <filesystem>

#include <utils/attachments.h>
#include <utils/vkdefault.h>

#include <graphicsManager/graphicsInterface.h>

namespace moon::deferredGraphics {

// The curve which fits the high dynamic range of the frame into the range of the screen.
// The values must match TONE_MAPPING_* in shaders/postProcessing/postProcessing.frag.
enum class ToneMapping : uint32_t {
    none,   // values above one are clipped
    aces,   // filmic curve, fitted to ACES by K. Narkowicz; per channel: the bright colours drift towards yellow
    agx,    // AgX by T. Sobotka, the polynomial fit: the bright colours keep their hue going to white
    agxPunchy,  // AgX with more contrast and saturation
};

// read in every frame, a change needs no update
struct PostProcessingParameters {
    ToneMapping toneMapping{ ToneMapping::none };
    float exposure{ 1.0f };     // scales the frame before the curve, unused without tone mapping
};

// The last stage: puts the ready images together and draws them right into the window, in the pass of the window.
class PostProcessing
{
public:
    struct Inputs {
        utils::AttachmentName baseColor;
        utils::AttachmentName blur;
        utils::AttachmentName bloom;
        utils::AttachmentName boundingBox;
    };

private:
    utils::vkDefault::PipelineLayout        pipelineLayout;
    utils::vkDefault::Pipeline              pipeline;
    utils::vkDefault::DescriptorSetLayout   descriptorSetLayout;

    utils::vkDefault::DescriptorPool        descriptorPool;
    utils::vkDefault::DescriptorSets        descriptorSets;

    void createPipeline(VkDevice device, const std::filesystem::path& shadersPath, const graphicsManager::WindowTarget& window);
    void createDescriptors(VkDevice device, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase);

public:
    PostProcessing() = default;
    PostProcessing(VkDevice device, const std::filesystem::path& shadersPath, const graphicsManager::WindowTarget& window, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase);
    void draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex, const graphicsManager::PositionInWindow& position, const PostProcessingParameters& parameters) const;
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_POST_PROCESSING_H
