#ifndef MOON_WORKFLOWS_BLOOM_H
#define MOON_WORKFLOWS_BLOOM_H

#include "workflow.h"

namespace moon::workflows {

struct BloomParameters : workflows::Parameters {
    struct{
        utils::AttachmentName bloom;
    }in;
    struct{
        utils::AttachmentName bloom;
    }out;
    uint32_t attachmentsCount{ 8 };
    float filterRadius{ 1.0f };
    // each level of the blurred emission is added weaker by it: the wider the glow
    float strength{ 0.8f };
    // The levels add up: an even glow comes out brighter by 1 + strength + strength^2 + ... With this on, the sum is
    // scaled back by that: the bloom only spreads the light, an even glow stays as bright as it was emitted, and a
    // bright small one gives its halo some of its light. How much it glows is then only how bright it is.
    bool keepLight{ false };
    VkImageLayout inputImageLayout{ VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
};

class BloomGraphics : public Workflow
{
private:
    BloomParameters& parameters;

    std::vector<utils::Attachments> frames;
    const utils::Attachments* srcAttachment{nullptr};

    struct Downsample : public Workbody{
        const BloomParameters& parameters;
        Downsample() = default;
        Downsample(const BloomParameters& parameters) : parameters(parameters) {};
        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) override;
    }downsample;

    struct Upsample : public Workbody{
        const BloomParameters& parameters;
        Upsample() = default;
        Upsample(const BloomParameters& parameters) : parameters(parameters) {};
        void create(const workflows::ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) override;
    }upsample;

    void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) override;

public:
    BloomGraphics() = default;
    BloomGraphics(BloomParameters& parameters);

    void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_BLOOM_H
