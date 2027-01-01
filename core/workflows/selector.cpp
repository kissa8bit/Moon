#include "selector.h"

#include <utils/operations.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

SelectorGraphics::SelectorGraphics(SelectorParameters& parameters, utils::Cursor** cursor) : parameters(parameters), selector(parameters), cursor(cursor) {}

void SelectorGraphics::Selector::create(const utils::ShaderNames& shadersNames, VkDevice device) {
    const utils::Bindings bindings = {
        { utils::Binding::storageBuffer, utils::Binding::compute },
        { utils::Binding::texture, utils::Binding::compute },
        { utils::Binding::texture, utils::Binding::compute }
    };
    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);

    pipeline = utils::Pipeline(device, utils::PipelineDescription()
        .set(utils::Shaders{ parameters.shadersPath, shadersNames })
        .set(utils::SetLayouts{ bindings }));
}

void SelectorGraphics::create(utils::AttachmentsDatabase& aDatabase) {
    const utils::ShaderNames shaderNames = {
        {utils::ShaderType::Compute, "selector/selectorComp.spv"}
    };
    selector.create(shaderNames, device);
}

void SelectorGraphics::updateDescriptors(const utils::AttachmentsDatabase& aDatabase) {
    if (!cursor || !*cursor) return;

    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        selector.descriptorSets.write(i, {
            (*cursor)->resource(),
            aDatabase.resource(parameters.in.normal, i),
            aDatabase.resource(parameters.in.depth, i, parameters.in.defaultDepthTexture)
        });
    }
}

void SelectorGraphics::record(const utils::FrameCommandBuffer& commandBuffer){
    if (!parameters.enable || !cursor || !*cursor) return;

    selector.pipeline.bind(commandBuffer);
    selector.pipeline.bindDescriptorSets(commandBuffer, { selector.descriptorSets.at(commandBuffer) });
    vkCmdDispatch(commandBuffer, 1, 1, 1);
}

} // moon::workflows
