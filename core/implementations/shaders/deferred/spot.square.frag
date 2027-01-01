#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/colorFunctions.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"

#include "../../../deferredGraphics/shaders/__methods__/lightOutput.glsl"
#include "spot.glsl"

layout(location = 0) in vec4 eyePosition;

layout(set = 1, input_attachment_index = 0, binding = 0) uniform subpassInput inNormalTexture;
layout(set = 1, input_attachment_index = 1, binding = 1) uniform subpassInput inBaseColorTexture;
layout(set = 1, input_attachment_index = 2, binding = 2) uniform subpassInput inDepthTexture;
layout(set = 0, binding = 1) uniform MediumBufferObject {
    Medium medium;
};

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 2, binding = 2) uniform sampler2D shadowMap;
layout(set = 2, binding = 1) uniform sampler2D lightTexture;

void main() {
    vec4 normal = subpassLoad(inNormalTexture);
    vec4 color = subpassLoad(inBaseColorTexture);
    float depth = subpassLoad(inDepthTexture).x;

    bool outlining = uint((0xff000000 & floatBitsToUint(normal.b)) >> 24) == 1;

    vec2 screenUV = gl_FragCoord.xy / global.viewport;
    vec3 worldPos = reconstructPosition(global.invViewProj, screenUV, depth);
    const vec3 eye = eyePosition.xyz;
    const vec3 ray = viewRay(global.invViewProj, screenUV, eye);
    const float way = mediumWay(depth, length(worldPos - eye));

    vec4 surface = color;
    if (!outlining) {
        surface = calcLight(worldPos, decodeSphericalNormal(normal.xy), normal.b, color, eyePosition, shadowMap, lightTexture, SPOT_LIGHTING_TYPE_SQUARE);
        surface.rgb *= throughMedium(medium, eye, ray, way);
    }
    writeLight(surface, calcLightAir(medium, eye, ray, way, shadowMap, lightTexture, SPOT_LIGHTING_TYPE_SQUARE));
}
