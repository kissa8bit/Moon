#ifndef BASE_PRIMITIVE_OUTPUT
#define BASE_PRIMITIVE_OUTPUT

// G-buffer output of the analytic primitives, the layout is the same as in base.frag.

#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"
#include "surface.glsl"

layout(location = 0) out vec4 outNormal;
layout(location = 1) out vec4 outBaseColor;
layout(location = 2) out vec4 outEmissiveColor;

// glow - the share of the object bloom colour which this fragment shows, it is emitted or painted
// on the surface according to the material; emission - emitted besides
void writeGBuffer(const in Surface surface, const in float glow, const in vec3 emission) {
    const uint roughness = uint(255.0 * clamp(surface.roughness, MIN_ROUGHNESS, 1.0));
    const uint metallic = uint(255.0 * clamp(surface.metallic, 0.0, 1.0));
    const uint ao = 255u;
    const float params = uintBitsToFloat(roughness | (metallic << 8) | (ao << 16));
    const float number = uintBitsToFloat(pc.number);

    outNormal = vec4(encodeSphericalNormal(surface.normal), params, number);
    outBaseColor = vec4(mix(surface.color, object.bloomColor.rgb, glow * pc.glowPaint), 1.0);
    outEmissiveColor = vec4(glow * (1.0 - pc.glowPaint) * object.bloomColor.rgb + emission, 1.0);
}

void writeGBuffer(const in Surface surface, const in float glow) {
    writeGBuffer(surface, glow, vec3(0.0));
}

void writeGBuffer(const in Surface surface) {
    writeGBuffer(surface, 1.0);
}

#endif
