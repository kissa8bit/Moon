#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"
#include "../../../deferredGraphics/shaders/__methods__/lightOutput.glsl"

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 1, input_attachment_index = 2, binding = 2) uniform subpassInput inDepthTexture;
layout(set = 0, binding = 1) uniform MediumBufferObject {
    Medium medium;
};
layout(set = 3, binding = 0) uniform samplerCube samplerCubeMap;

layout(location = 0) in vec3 inUVW;
layout(location = 1) in vec4 constColor;
layout(location = 2) in vec4 colorFactor;
layout(location = 3) flat in vec3 meanColor;

// The sky is seen where nothing is drawn, and it lights the air before everything: the light comes to it from all sides,
// so it scatters the mean of the sky, and what is far in it turns into the sky. The sky is not a surface: it goes with the
// air, where neither the occlusion nor the reflections get.
void main() {
    const float depth = subpassLoad(inDepthTexture).x;
    const vec3 eye = viewPosition(global.view);
    const vec2 screenUV = gl_FragCoord.xy / global.viewport;
    const vec3 worldPos = reconstructPosition(global.invViewProj, screenUV, depth);
    const float through = throughMedium(medium, eye, viewRay(global.invViewProj, screenUV, eye), mediumWay(depth, length(worldPos - eye)));

    // read everywhere: under a condition the level of the texture would be wrong at the edges of the objects
    const vec4 color = colorFactor * texture(samplerCubeMap, inUVW) + constColor;
    const float seen = depth < 1.0 ? 0.0 : 1.0;
    const vec3 air = meanColor * medium.color.rgb * (1.0 - through);
    writeLight(vec4(0.0, 0.0, 0.0, seen), seen * through * color.rgb + air);
}
