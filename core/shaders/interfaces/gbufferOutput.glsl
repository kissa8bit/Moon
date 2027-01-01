#ifndef GBUFFER_OUTPUT_GLSL
#define GBUFFER_OUTPUT_GLSL

// What every shader drawing into the G-buffer has to do, the engine's own and those the applications give
// (interfaces::ObjectShaders): the set 1 and the outputs of the pass. A fragment shader ends with writeGBuffer.
// One that writes gl_FragDepth defines FRAGMENT_DEPTH as it and declares it again, both before the includes.

#include "shaders/methods/geometry.glsl"
#include "shaders/methods/packing.glsl"

#ifndef FRAGMENT_DEPTH
#define FRAGMENT_DEPTH gl_FragCoord.z
#endif

layout(constant_id = 0) const int layerIndex = 0;

layout(set = 1, binding = 0) uniform samplerCube samplerCubeMap;        // nothing writes it yet
layout(set = 1, binding = 1) uniform sampler2D prevLayerDepthMap;
layout(set = 1, binding = 2) uniform sampler2D prevLayerColorMap;

layout(location = 0) out vec4 outNormal;
layout(location = 1) out vec4 outBaseColor;
layout(location = 2) out vec4 outEmissiveColor;

// The layers go into the depth: each shows what the one before it covers, and nothing where that is opaque.
bool hiddenByPrevLayer() {
    if (layerIndex == 0) return false;
    const vec2 uv = gl_FragCoord.xy / textureSize(prevLayerDepthMap, 0);
    return texture(prevLayerColorMap, uv).a >= 0.999 || FRAGMENT_DEPTH <= texture(prevLayerDepthMap, uv).x + 1e-6;
}

// number - of the primitive, the model gives it (see interfaces::Model::render); the roughness, the
// metallic and the ambient occlusion from 0 to 1. The hidden fragment is dropped here, in the end, so that the shader
// takes its derivatives before.
void writeGBuffer(const in vec3 normal, const in float roughness, const in float metallic, const in float ao,
                  const in vec4 color, const in vec4 emission, const in uint number) {
    if (hiddenByPrevLayer()) discard;
    outNormal = vec4(encodeSphericalNormal(normal), packSurface(roughness, metallic, ao), uintBitsToFloat(number));
    outBaseColor = color;
    outEmissiveColor = emission;
}

// An outline is shown in its colour, without the light. The less the alpha is, the more it glows.
void writeOutline(const in vec4 color) {
    outNormal = vec4(0.0, 0.0, packOutline(), 0.0);
    outBaseColor = vec4(color.rgb, 1.0);
    outEmissiveColor = vec4((1.0 - color.a) * color.rgb, 1.0);
}

#endif
