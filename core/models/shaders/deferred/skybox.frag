#version 450

#include "shaders/interfaces/gbufferInput.glsl"
#include "shaders/interfaces/lightOutput.glsl"

layout(set = 3, binding = 0) uniform samplerCube samplerCubeMap;

layout(location = 0) in vec3 inUVW;
layout(location = 1) in vec4 constColor;
layout(location = 2) in vec4 colorFactor;
layout(location = 3) flat in vec3 meanColor;

// The sky is seen where nothing is drawn, and it lights the air before everything: the light comes to it from all sides,
// so it scatters the mean of the sky, and what is far in it turns into the sky. The sky is not a surface: it goes with the
// air, where neither the occlusion nor the reflections get.
void main() {
    const Pixel pixel = readPixel();
    const float through = throughMedium(medium, pixel);

    // read everywhere: under a condition the level of the texture would be wrong at the edges of the objects
    const vec4 color = colorFactor * texture(samplerCubeMap, inUVW) + constColor;
    const float seen = pixel.depth < 1.0 ? 0.0 : 1.0;
    const vec3 air = meanColor * medium.color.rgb * (1.0 - through);
    writeLight(vec4(0.0, 0.0, 0.0, seen), seen * through * color.rgb + air);
}
