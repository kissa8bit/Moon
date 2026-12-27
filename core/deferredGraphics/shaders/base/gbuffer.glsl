#ifndef BASE_GBUFFER
#define BASE_GBUFFER

// What every shader drawing into the G-buffer has to do, the engine's own and those the applications give
// (workflows::ObjectShaders): the set 1 and the outputs of the pass. A fragment shader ends with writeGBuffer.
// One that writes gl_FragDepth defines FRAGMENT_DEPTH as it and declares it again, both before the includes.

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"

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

// number - of the primitive, the model gives it (see the counter of interfaces::Model::render); the roughness, the
// metallic and the ambient occlusion from 0 to 1. The hidden fragment is dropped here, in the end, so that the shader
// takes its derivatives before.
void writeGBuffer(const in vec3 normal, const in float roughness, const in float metallic, const in float ao,
                  const in vec4 color, const in vec4 emission, const in uint number) {
    if (hiddenByPrevLayer()) discard;
    const uint params = uint(255.0 * roughness) | (uint(255.0 * metallic) << 8) | (uint(255.0 * ao) << 16);
    outNormal = vec4(encodeSphericalNormal(normal), uintBitsToFloat(params), uintBitsToFloat(number));
    outBaseColor = color;
    outEmissiveColor = emission;
}

#endif
