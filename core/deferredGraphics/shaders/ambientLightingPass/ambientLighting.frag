#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/colorFunctions.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"
#include "../__methods__/lightOutput.glsl"

layout(push_constant) uniform PC {
    float minAmbientFactor;
} pc;

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 1, input_attachment_index = 0, binding = 0) uniform subpassInput inNormalTexture;
layout(set = 1, input_attachment_index = 1, binding = 1) uniform subpassInput inBaseColorTexture;
layout(set = 1, input_attachment_index = 2, binding = 2) uniform subpassInput inEmissiveTexture;
layout(set = 1, input_attachment_index = 3, binding = 3) uniform subpassInput inDepthTexture;
layout(set = 2, binding = 0) uniform MediumBufferObject {
    Medium medium;
};

layout(location = 1) out vec4 outBloom;

void main() {
    const vec4 normal = subpassLoad(inNormalTexture);
    const vec4 baseColorTexture = subpassLoad(inBaseColorTexture);
    const float ao = pc.minAmbientFactor * decodeParameter(0x00ff0000, 16, normal.b) / 255.0f;

    const vec4 emissive = subpassLoad(inEmissiveTexture);

    const float depth = subpassLoad(inDepthTexture).x;
    const vec3 eye = viewPosition(global.view);
    const vec2 screenUV = gl_FragCoord.xy / global.viewport;
    const vec3 worldPos = reconstructPosition(global.invViewProj, screenUV, depth);
    const float through = throughMedium(medium, eye, viewRay(global.invViewProj, screenUV, eye), mediumWay(depth, length(worldPos - eye)));

    // the ambient light comes white from all sides, the air scatters as much of it as it takes
    const vec3 air = pc.minAmbientFactor * medium.color.rgb * (1.0 - through);
    // where nothing is drawn the air alone is seen
    const bool airAlone = depth == 1.0 && through < 1.0;

    writeLight(vec4(through * ao * baseColorTexture.rgb, airAlone ? 1.0 : baseColorTexture.a), air);
    outBloom = vec4(through * emissive.rgb, emissive.a);
}
