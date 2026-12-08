#ifndef MOON_WORKFLOWS_SYMBOLS_H
#define MOON_WORKFLOWS_SYMBOLS_H

#include "overlay.h"

#include <interfaces/object.h>

namespace moon::workflows {

// Draws the lines of symbols over the frame: the objects of interfaces::ObjectType::symbols
// (entities::SymbolsObject), the other objects are not drawn here. The strokes show the colour of the object
// shaded as tubes, its bloom colour glows along their middles.
class SymbolsGraphics : public OverlayGraphics {
private:
    const interfaces::Objects* objects{ nullptr };
    utils::vkDefault::DescriptorSetLayout objectDescriptorSetLayout;   // set 2

    void createPipelines() override;
    void draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) override;

public:
    SymbolsGraphics(OverlayParameters& parameters, const interfaces::Objects* objects = nullptr);
};

} // moon::workflows

#endif // MOON_WORKFLOWS_SYMBOLS_H
