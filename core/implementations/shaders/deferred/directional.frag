#version 450

#include "shaders/methods/constants.glsl"
#include "shaders/methods/lightDrop.glsl"
#include "shaders/methods/pbr.glsl"
#include "shaders/methods/shadow.glsl"
#include "shaders/interfaces/gbufferInput.glsl"
#include "shaders/interfaces/lightOutput.glsl"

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

vec4 lightSurface(const in Pixel pixel, const in vec3 lightDir) {
    if (checkZeroNormal(pixel.normal)) {
        return vec4(0.0);
    }

    // Transform fragment to light (shadow camera) space and project
    const vec4 localPosition = light.view * vec4(pixel.position, 1.0);
    const vec3 ndcCoords = normalizedCoords(light.proj, localPosition);

    // The light reaches everything, as the sun does: the ortho frustum only bounds where it casts shadows, the shadow
    // map is sampled inside it alone.
    const bool inside = ndcCoords.x >= 0.0 && ndcCoords.x <= 1.0 &&
                        ndcCoords.y >= 0.0 && ndcCoords.y <= 1.0 &&
                        ndcCoords.z >= 0.0 && ndcCoords.z <= 1.0;
    const float shadowFactor = inside ? calcShadowFactor(light.proj, shadowMap, ndcCoords) : 1.0;

    // Simulate a point at infinity so pbr() gets the correct constant direction for all fragments.
    const vec4 pbrColor = pbr(pixel.position, pixel.normal, pixel.params, pixel.color, pixel.eye, light.color, pixel.position + lightDir);

    return vec4(shadowFactor * powerAt(localPosition) * pbrColor.xyz, pbrColor.a);
}

void main() {
    const Pixel pixel = readPixel();
    const float through = throughMedium(medium, pixel);

    // Light direction is the forward (-Z) axis of the light's view space, expressed in world space.
    const vec3 lightDir = -getNDirection(light.view);

    const bool drawn = pixel.depth < 1.0;
    vec4 surface = pixel.color;
    if (!pixel.outlining) {
        surface = drawn ? lightSurface(pixel, lightDir) : vec4(0.0);
        surface.rgb *= through;
    }

    vec3 air = vec3(0.0);
    if (lightsAir) {
        // the air is lit everywhere, as if nothing cast shadows in it, as brightly as at the eye
        const float power = powerAt(light.view * vec4(pixel.eye, 1.0));
        air = power * light.color.rgb * medium.color.rgb * MEDIUM_PHASE * (1.0 - through);
        // where nothing is drawn the air alone is seen
        if (!drawn && through < 1.0) surface.a = 1.0;
    }
    writeLight(surface, air);
}
