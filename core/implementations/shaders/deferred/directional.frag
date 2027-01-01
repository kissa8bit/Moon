#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/colorFunctions.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"
#include "../../../workflows/shaders/__methods__/lightDrop.glsl"
#include "../../../workflows/shaders/__methods__/pbr.glsl"
#include "../../../workflows/shaders/__methods__/shadow.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"
#include "../../../deferredGraphics/shaders/__methods__/lightOutput.glsl"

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

layout(set = 2, binding = 0) uniform LightBufferObject {
    mat4 proj;
    mat4 view;
    vec4 color;
    vec4 prop;
} light;

layout(constant_id = 0) const int scattering = SCATTERING_OFF;
const bool lightsAir = scattering != SCATTERING_OFF;

// The light of a point at infinity does not weaken with the way; it drops by the depth only when a drop is given.
float powerAt(const in vec4 localPosition) {
    const float dropFactor = light.prop.w;
    return light.prop.z / (dropFactor > 0.0 ? lightDrop(dropFactor * max(-localPosition.z, 0.01)) : 1.0);
}

vec4 lightSurface(const in vec3 worldPos, const in vec3 lightDir, const in vec4 normal, const in vec4 color) {
    const vec3 decodedNormal = decodeSphericalNormal(normal.xy);
    if (checkZeroNormal(decodedNormal)) {
        return vec4(0.0);
    }

    // Transform fragment to light (shadow camera) space and project
    const vec4 localPosition = light.view * vec4(worldPos, 1.0);
    const vec3 ndcCoords = normalizedCoords(light.proj, localPosition);

    // The light reaches everything, as the sun does: the ortho frustum only bounds where it casts shadows, the shadow
    // map is sampled inside it alone.
    const bool inside = ndcCoords.x >= 0.0 && ndcCoords.x <= 1.0 &&
                        ndcCoords.y >= 0.0 && ndcCoords.y <= 1.0 &&
                        ndcCoords.z >= 0.0 && ndcCoords.z <= 1.0;
    const float shadowFactor = inside ? calcShadowFactor(light.proj, shadowMap, ndcCoords) : 1.0;

    // Simulate a point at infinity so pbr() gets the correct constant direction for all fragments.
    const vec4 pbrColor = pbr(worldPos, decodedNormal, normal.b, color, eyePosition, light.color, worldPos + lightDir);

    return vec4(shadowFactor * powerAt(localPosition) * pbrColor.xyz, pbrColor.a);
}

void main() {
    const vec4 normal   = subpassLoad(inNormalTexture);
    const vec4 color    = subpassLoad(inBaseColorTexture);
    const float depth   = subpassLoad(inDepthTexture).x;

    const bool outlining = uint((0xff000000 & floatBitsToUint(normal.b)) >> 24) == 1;

    const vec2 screenUV = gl_FragCoord.xy / global.viewport;
    const vec3 worldPos = reconstructPosition(global.invViewProj, screenUV, depth);
    const vec3 eye = eyePosition.xyz;
    const vec3 ray = viewRay(global.invViewProj, screenUV, eye);
    const float through = throughMedium(medium, eye, ray, mediumWay(depth, length(worldPos - eye)));

    // Light direction is the forward (-Z) axis of the light's view space, expressed in world space.
    const vec3 lightDir = -getNDirection(light.view);

    const bool drawn = depth < 1.0;
    vec4 surface = color;
    if (!outlining) {
        surface = drawn ? lightSurface(worldPos, lightDir, normal, color) : vec4(0.0);
        surface.rgb *= through;
    }

    vec3 air = vec3(0.0);
    if (lightsAir) {
        // the air is lit everywhere, as if nothing cast shadows in it, as brightly as at the eye
        const float power = powerAt(light.view * eyePosition);
        air = power * light.color.rgb * medium.color.rgb * MEDIUM_PHASE * (1.0 - through);
        // where nothing is drawn the air alone is seen
        if (!drawn && through < 1.0) surface.a = 1.0;
    }
    writeLight(surface, air);
}
