#ifndef MOON_WORKFLOWS_SELECTOR_H
#define MOON_WORKFLOWS_SELECTOR_H

#include <interfaces/workflow.h>
#include <utils/cursor.h>
#include <utils/passDescriptorSets.h>
#include <utils/pipeline.h>

namespace moon::workflows {

struct SelectorParameters : interfaces::WorkflowParameters {
    struct{
        utils::AttachmentName normal;
        utils::AttachmentName depth;
        utils::ImageName defaultDepthTexture;
    }in;
};

class SelectorGraphics : public interfaces::Workflow
{
private:
    SelectorParameters& parameters;
    utils::Cursor** cursor{ nullptr };

    struct Selector {
        const SelectorParameters& parameters;
        utils::Pipeline pipeline;
        utils::PassDescriptorSets descriptorSets;
        Selector(const SelectorParameters& parameters) : parameters(parameters) {};
        void create(const utils::ShaderNames& shadersNames, const utils::Device& device);
    }selector;

public:
    SelectorGraphics(SelectorParameters& parameters, utils::Cursor** cursor);

    void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) override;
    void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) override;
    void record(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SELECTOR_H
