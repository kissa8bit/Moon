#include "postProcessing.h"

namespace moon::deferredGraphics {

namespace {

// must match PC in the both shaders
struct PostProcessingPushConst {
    graphicsManager::PositionInWindow position;
    uint32_t toneMapping;
    float exposure;
};

}

PostProcessing::PostProcessing(const utils::Device& device, const std::filesystem::path& shadersPath, const utils::RenderTarget& window, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase) {
    createDescriptors(device, resourceCount, in, aDatabase);
    createPipeline(device, shadersPath, window);
}

void PostProcessing::createDescriptors(const utils::Device& device, uint32_t resourceCount, const Inputs& in, const utils::AttachmentsDatabase& aDatabase) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, resourceCount);

    for (uint32_t i = 0; i < resourceCount; i++) {
        descriptorSets.write(i, {
            aDatabase.resource(in.baseColor, i),
            aDatabase.resource(in.blur, i),
            aDatabase.resource(in.bloom, i),
            aDatabase.resource(in.boundingBox, i)
        });
    }
}

void PostProcessing::createPipeline(const utils::Device& device, const std::filesystem::path& shadersPath, const utils::RenderTarget& window) {
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Vertex, "postProcessing/postProcessingVert.spv"},
        {utils::ShaderType::Fragment, "postProcessing/postProcessingFrag.spv"}
    };
    pipeline = utils::Pipeline(device, window, utils::PipelineDescription()
        .set(utils::Shaders{ shadersPath, shaderNames })
        .set(utils::SetLayouts{ descriptorSets.layout().bindings })
        .set(utils::PushConstants{ sizeof(PostProcessingPushConst) })
        .set(utils::Blends{ utils::Blend::replace }));
}

void PostProcessing::draw(const utils::FrameCommandBuffer& commandBuffer, const graphicsManager::PositionInWindow& position, const PostProcessingParameters& parameters) const {
    const PostProcessingPushConst pushConst{ position, static_cast<uint32_t>(parameters.toneMapping), parameters.exposure };
    pipeline.pushConstants(commandBuffer, pushConst);
    pipeline.bind(commandBuffer);
    pipeline.bindDescriptorSets(commandBuffer, { descriptorSets.at(commandBuffer) });
    commandBuffer.draw(6);
}

} // moon::deferredGraphics
