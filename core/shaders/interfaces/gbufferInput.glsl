#ifndef GBUFFER_INPUT_GLSL
#define GBUFFER_INPUT_GLSL

// What the passes of the light read, as gbufferOutput.glsl has written it: the set 1.

#include "shaders/interfaces/scene.glsl"
#include "shaders/methods/geometry.glsl"
#include "shaders/methods/packing.glsl"

layout(set = 1, input_attachment_index = 0, binding = 0) uniform subpassInput inNormal;
layout(set = 1, input_attachment_index = 1, binding = 1) uniform subpassInput inBaseColor;
layout(set = 1, input_attachment_index = 2, binding = 2) uniform subpassInput inDepth;

// What is seen in the pixel, and how it is seen: the ray goes from the eye through it, the way is for throughMedium.
struct Pixel {
    vec3 position;
    vec3 normal;
    vec4 color;
    float params;       // the roughness, the metallic and the ambient occlusion, see packing.glsl
    float depth;        // 1 - nothing is drawn
    bool outlining;     // it is of an outline: its colour is shown as it is, without the light
    vec3 eye;
    vec3 ray;
    float way;
};

Pixel readPixel() {
    const vec4 normal = subpassLoad(inNormal);
    const vec2 screenUV = gl_FragCoord.xy / global.viewport;

    Pixel pixel;
    pixel.depth = subpassLoad(inDepth).x;
    pixel.position = reconstructPosition(global.invViewProj, screenUV, pixel.depth);
    pixel.normal = decodeSphericalNormal(normal.xy);
    pixel.color = subpassLoad(inBaseColor);
    pixel.params = normal.b;
    pixel.outlining = isOutline(normal.b);
    pixel.eye = viewPosition(global.view);
    pixel.ray = viewRay(global.invViewProj, screenUV, pixel.eye);
    pixel.way = mediumWay(pixel.depth, length(pixel.position - pixel.eye));
    return pixel;
}

float throughMedium(const in Medium medium, const in Pixel pixel) {
    return throughMedium(medium, pixel.eye, pixel.ray, pixel.way);
}

#endif
