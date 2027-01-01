#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/colorFunctions.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"

#include "../../../deferredGraphics/shaders/__methods__/lightOutput.glsl"
#include "point.glsl"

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

layout(constant_id = 0) const int scattering = SCATTERING_OFF;
const bool lightsAir = scattering != SCATTERING_OFF;

void main() {
    vec4 normal = subpassLoad(inNormalTexture);
    vec4 color = subpassLoad(inBaseColorTexture);
    float depth = subpassLoad(inDepthTexture).x;

    bool outlining = uint((0xff000000 & floatBitsToUint(normal.b)) >> 24) == 1;

    vec2 screenUV = gl_FragCoord.xy / global.viewport;
    vec3 worldPos = reconstructPosition(global.invViewProj, screenUV, depth);

    // Scene geometry is outside the point light radius
    if (!lightsAir && !outlining && length(worldPos - light.position.xyz) > light.prop.x) {
        discard;
    }

    const vec3 eye = eyePosition.xyz;
    const vec3 ray = viewRay(global.invViewProj, screenUV, eye);
    const float way = mediumWay(depth, length(worldPos - eye));

    vec4 surface = color;
    if (!outlining) {
        surface = calcPointLight(worldPos, decodeSphericalNormal(normal.xy), normal.b, color, eyePosition);
        surface.rgb *= throughMedium(medium, eye, ray, way);
    }
    const vec3 air = lightsAir ? calcPointLightAir(medium, eye, ray, way) : vec3(0.0);
    writeLight(surface, air);
}
