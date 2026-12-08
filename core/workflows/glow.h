#ifndef MOON_WORKFLOWS_GLOW_H
#define MOON_WORKFLOWS_GLOW_H

#include <vector>

#include "overlay.h"

#include <math/linearAlgebra.h>

namespace moon::workflows {

// A soft round glow facing the camera: light added to the frame, it hides nothing. It is not an object,
// only these numbers, the application changes them every frame as it wishes.
struct Glow {
    math::vec4 place{ 0.0f };   // xyz - the centre in world space, w - the radius, 0 - not drawn
    math::vec4 color{ 0.0f };   // rgb - the light; a - its share shown in the frame as it is, the rest is spread by the bloom
};

// must match shaders/glow/glow.vert
static_assert(sizeof(Glow) == 32, "the layout differs from the shader block");

// A list of glows, bound to the graphics as it is (see deferredGraphics::DeferredGraphics::bind)
using Glows = std::vector<Glow>;

// Draws the glows of the bound lists over the frame. Every frame they are gathered into a buffer of that
// frame, which grows when they do not fit, and drawn at once.
class GlowGraphics : public OverlayGraphics {
private:
    const std::vector<const Glows*>* glowLists{ nullptr };

    struct GlowsBuffer {
        utils::vkDefault::Buffer buffer;
        uint32_t capacity{ 0 };
        uint32_t count{ 0 };        // of the glows in it
        uint32_t recorded{ 0 };     // the count the command buffer was recorded for
    };
    std::vector<GlowsBuffer> glowsBuffers;
    Glows gathered;

    void createPipelines() override;
    void createGlowsBuffer(uint32_t frameNumber, uint32_t capacity);
    void gatherGlows(uint32_t frameNumber);
    void updateCommandBuffer(utils::ResourceIndex resourceIndex) override;
    void draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) override;

public:
    GlowGraphics(OverlayParameters& parameters, const std::vector<const Glows*>* glowLists = nullptr);

    // gathers the glows of the frame before its command buffer is recorded
    void update(utils::ResourceIndex resourceIndex) override;
};

} // moon::workflows

#endif // MOON_WORKFLOWS_GLOW_H
