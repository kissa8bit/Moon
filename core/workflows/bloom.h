#ifndef MOON_WORKFLOWS_BLOOM_H
#define MOON_WORKFLOWS_BLOOM_H

#include <interfaces/workflow.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>

namespace moon::workflows {

struct BloomParameters : interfaces::WorkflowParameters {
    // What glows, its light is spread in the image itself. It is of rgba16f and has BloomGraphics::usage, its sampler
    // stays at the edge.
    // The colour of the frame gives there its light over the threshold, it is of the same kind. Without it only what is in
    // the image is spread.
    struct{
        utils::AttachmentName bloom;
        utils::AttachmentName color;
    }inOut;
    struct{
        // nobody reads them from this workflow on: its own images are made in their memory, as many as fit there
        std::vector<utils::AttachmentName> spent;
    }in;
    uint32_t attachmentsCount{ 8 };     // with that image, each next one is half as large
    float threshold{ 1.0f };            // of the brightness of the colour
    float filterRadius{ 1.0f };
    // each level of the blurred emission is added weaker by it: the wider the glow
    float strength{ 0.8f };
    // The levels add up: an even glow comes out brighter by 1 + strength + strength^2 + ... With this on, the sum is
    // scaled back by that: the bloom only spreads the light, an even glow stays as bright as it was emitted, and a
    // bright small one gives its halo some of its light. How much it glows is then only how bright it is.
    bool keepLight{ false };
};

class BloomGraphics : public interfaces::Workflow
{
private:
    BloomParameters& parameters;

    const utils::Attachments* image{ nullptr };
    const utils::Attachments* color{ nullptr };
    std::vector<utils::Attachments> smaller;
    // 0 is the image
    const utils::Attachments& level(uint32_t index) const;

    // moves the bright light from the colour to the image
    struct Threshold {
        const BloomParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        Threshold(const BloomParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device);
    } threshold;

    // from one level to the next one, by one set for each level of each frame
    struct Resampling {
        const BloomParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        Resampling(const BloomParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, VkDevice device);
    };
    Resampling downsample;
    Resampling upsample;

public:
    static constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    BloomGraphics() = default;
    BloomGraphics(BloomParameters& parameters);

    void create(utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BLOOM_H
