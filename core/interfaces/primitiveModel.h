#ifndef MOON_INTERFACES_PRIMITIVE_MODEL_H
#define MOON_INTERFACES_PRIMITIVE_MODEL_H

#include <cstddef>
#include <cstdint>

#include "model.h"

namespace moon::interfaces {

// The kind of an analytic primitive, selects the shaders that draw it into the G-buffer.
enum class PrimitiveType : uint32_t {
    ring,
    sphere,
    plane,
};

// The function that builds the relief of a procedural surface.
// The values must match PATTERN_* in shaders/base/surface.glsl.
enum class SurfacePattern : uint32_t {
    smooth,
    grain,      // fine isotropic noise
    brushed,    // scratches along circles around the local Z axis
    crumbs,     // small faceted chips scattered over the local XY plane
    veined,     // polished stone cut along the local XY plane, the veins use the wear colour and properties
};

// Procedural material of an analytic primitive, evaluated by shaders/base/surface.glsl.
// Sizes are in object space units.
struct PrimitiveMaterial {
    math::vec4 baseColor{ 1.0f };   // tinted by the object colour
    math::vec4 wearColor{ 1.0f };   // colour of the worn spots, not tinted
    float metallic{ 0.0f };
    float roughness{ 0.5f };

    SurfacePattern pattern{ SurfacePattern::smooth };
    float patternScale{ 0.03f };    // size of the relief features
    float bumpStrength{ 0.0f };     // slope of the relief
    float patternContrast{ 0.0f };  // how much the relief changes the colour and the roughness

    float wearAmount{ 0.0f };       // 0 - no spots, 1 - almost fully worn; for veined: width of the veins
    float wearScale{ 0.4f };        // size of the spots
    float wearRoughness{ 0.8f };
    float wearMetallic{ 0.0f };
    float wearBump{ 1.0f };         // multiplier of bumpStrength inside the spots
    float wearGrain{ 0.0f };        // breaks the spots into grains of the relief size

    // The object bloom colour is emitted by the whole surface. A positive width gathers it near
    // the edges: at both ends of the gap of a ring, along the silhouette of a sphere.
    float glowWidth{ 0.0f };
    // The share of that colour which is painted on the surface instead of being emitted: 0 - it glows,
    // 1 - it is the colour of the surface there and is lit as any other.
    float glowPaint{ 0.0f };
};

// Push constant of the primitive pipelines, must match the block in shaders/base/primitive.glsl.
struct PrimitivePushConstant {
    PrimitiveMaterial material;
    uint32_t number;                // primitive index written to the G-buffer
};

static_assert(offsetof(PrimitivePushConstant, number) == 88, "the layout differs from the shader block");
static_assert(sizeof(PrimitivePushConstant) <= 128, "exceeds the push constant size guaranteed by Vulkan");

// A model of an analytic primitive: it has no vertex or index buffers, the geometry is built
// by the shaders from the object uniform buffer. Drawn through implementations::PrimitiveObject.
class PrimitiveModel : public Model {
public:
    virtual PrimitiveType primitiveType() const = 0;
};

} // moon::interfaces

#endif // MOON_INTERFACES_PRIMITIVE_MODEL_H
