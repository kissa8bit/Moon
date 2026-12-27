#ifndef SCATTERING_BASE
#define SCATTERING_BASE

#include "../__methods__/lightDrop.glsl"
#include "../__methods__/geometricFunctions.glsl"
#include "../__methods__/defines.glsl"
#include "../__methods__/medium.glsl"

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 1, binding = 0) uniform sampler2D depthTexture;
layout(set = 3, binding = 0) uniform MediumBufferObject {
    Medium medium;
};

layout(set = 2, binding = 0) uniform sampler2D shadowMap;

layout(set = 4, binding = 0) uniform LightBufferObject {
    mat4 proj;
    mat4 view;
    vec4 color;
    vec4 prop;
} light;
layout(set = 4, binding = 1) uniform sampler2D lightTexture;

layout(push_constant) uniform PC {
    int steps;
} pc;

// The light that comes to a point of the air inside the spot, but for its power and its drop.
vec3 lightAt(const in vec3 position, const in uint type) {
    const vec3 coordinates = normalizedCoords(light.proj, light.view * vec4(position, 1.0));
    if (coordinates.z >= textureLod(shadowMap, coordinates.xy, 0.0).x) {
        return vec3(0.0);
    }
    const float distribusion = lightDistribusion(position, light.proj, light.view, light.prop.x, light.prop.y, type);
    return distribusion * max(light.color, textureLod(lightTexture, coordinates.xy, 0.0)).rgb;
}

// The light the air scatters towards the eye on the way of the ray: what calcLightAir of the spot gives, but only where the
// light gets to through the shadow map. The steps are even in the angle seen from the light, see LitAir.
vec3 lightScattering(const in uint type) {
    const vec2 screenUV = gl_FragCoord.xy / global.viewport;
    const float depth = texture(depthTexture, screenUV).r;
    const vec3 eye = viewPosition(global.view);
    const vec3 ray = viewRay(global.invViewProj, screenUV, eye);
    const float way = mediumWay(depth, length(reconstructPosition(global.invViewProj, screenUV, depth) - eye));

    const vec2 part = partInSpot(light.proj, type, (light.view * vec4(eye, 1.0)).xyz, mat3(light.view) * ray);
    const LitAir air = litAir(viewPosition(light.view) - eye, ray, part, way);
    if (air.angles.x >= air.angles.y) {
        return vec3(0.0);
    }

    const float stride = (air.angles.y - air.angles.x) / float(pc.steps);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < pc.steps; ++i) {
        const float place = airPlace(air, air.angles.x + (float(i) + 0.5) * stride);
        sum += mediumScatter(medium, eye, ray, place) * lightAt(eye + place * ray, type);
    }
    return stride / air.aside * sum * light.prop.z / lightDrop(max(light.prop.w, 0.01)) * medium.color.rgb;
}

#endif
