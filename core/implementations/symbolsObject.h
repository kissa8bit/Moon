#ifndef MOON_IMPLEMENTATIONS_SYMBOLS_OBJECT_H
#define MOON_IMPLEMENTATIONS_SYMBOLS_OBJECT_H

#include <cstddef>
#include <cstdint>

#include <utils/vkdefault.h>
#include <utils/device.h>
#include <utils/buffer.h>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>

namespace moon::implementations {

// A line of symbols laid over the frame by workflows::SymbolsGraphics. It has no model: the symbols are drawn
// with round strokes from its uniform buffer alone, and it is not a part of the scene.
class SymbolsObject : public interfaces::Object {
public:
    // the most symbols in a line
    static constexpr uint32_t capacity = 16;

    // sizes of a symbol and of the space between the symbols, in heights of a symbol,
    // must match SYMBOL_WIDTH and SYMBOL_GAP in shaders/symbols/symbols.glsl
    static constexpr float symbolWidth = 0.56f;
    static constexpr float symbolGap = 0.2f;

    // the codes of the symbols, 0 - 9 are the digits; must match shaders/symbols/symbols.frag
    enum Code : uint32_t {
        times = 10,     // a times sign, as in x12
        minus = 11,
        space = 12,
    };

    // must match the block in shaders/symbols/symbols.glsl
    struct Buffer {
        alignas(16) math::mat4 modelMatrix;
        alignas(16) math::vec4 color{ 1.0f };       // of the strokes
        alignas(16) math::vec4 bloom{ 0.0f };       // glows along the middles of the strokes
        alignas(4) float height{ 0.0f };            // of the symbols, 0 - nothing is drawn
        alignas(4) float stroke{ 0.0f };            // radius of the strokes
        alignas(4) float metallic{ 0.0f };
        alignas(4) float roughness{ 0.5f };
        alignas(4) float glowPaint{ 0.0f };         // the share of the bloom colour painted on the strokes, the rest glows
        alignas(4) uint32_t count{ 0 };
        alignas(16) uint32_t codes[capacity / 4]{}; // a byte for each symbol, from the lowest one
    };

    SymbolsObject();
    Buffer& buffer(bool markDirty);

    void setTransformation(const math::mat4& transformation) override;

private:
    Buffer hostBuffer;
    utils::UniformBuffer uniformBuffer;

    void create(const utils::PhysicalDevice& device, VkCommandPool commandPool, uint32_t imageCount) override;
    void update(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) override;
    void createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount);
    utils::Buffers& buffers() override;
};

static_assert(offsetof(SymbolsObject::Buffer, height) == 96, "the layout differs from the shader block");
static_assert(offsetof(SymbolsObject::Buffer, codes) == 128, "the layout differs from the shader block");

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_SYMBOLS_OBJECT_H
