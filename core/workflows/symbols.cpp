#include "symbols.h"

#include <implementations/baseObject.h>

namespace moon::workflows {

SymbolsGraphics::SymbolsGraphics(OverlayParameters& parameters, const interfaces::Objects* objects)
    : OverlayGraphics(parameters), objects(objects)
{}

void SymbolsGraphics::createPipelines() {
    // the layout of a SymbolsObject: one uniform buffer, as of a BaseObject
    objectDescriptorSetLayout = implementations::BaseObject::createDescriptorSetLayout(device);
    createPipeline({ { ShaderType::Vertex, "symbols/symbolsVert.spv" }, { ShaderType::Fragment, "symbols/symbolsFrag.spv" } },
                   {}, { objectDescriptorSetLayout });
}

void SymbolsGraphics::draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) {
    if (!objects) return;
    for (const auto& object : *objects) {
        if (!object) continue;
        const auto mask = object->objectMask();
        if (!mask.type().has(interfaces::ObjectType::symbols)) continue;
        if (!mask.property().has(interfaces::ObjectProperty::enable)) continue;

        const VkDescriptorSet objectSet = object->getDescriptorSet(resourceIndex);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 2, 1, &objectSet, 0, nullptr);
        // a rectangle around the line, see shaders/symbols/symbols.vert
        vkCmdDraw(commandBuffer, 6, 1, 0, 0);
    }
}

} // moon::workflows
