#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/medium.glsl"
#include "../__methods__/lightOutput.glsl"

layout(set = 1, binding = 1) uniform samplerCube samplerCubeMap;

layout(set = 2, binding = 0) uniform MediumBufferObject {
    Medium medium;
};

layout(location = 0) in vec3 inUVW;
layout(location = 1) in vec4 constColor;
layout(location = 2) in vec4 colorFactor;
layout(location = 3) in vec3 eyeRay;
layout(location = 4) in vec3 eye;

// The depth test leaves only the pixels where nothing is drawn. The light the air scatters before the sky the lights add
// in their passes. The sky is not a surface: it goes with the air, where neither the occlusion nor the reflections get.
void main() {
    const vec4 color = colorFactor * texture(samplerCubeMap, inUVW) + constColor;
    const float through = throughMedium(medium, eye, normalize(eyeRay), -1.0);
    writeLight(vec4(0.0, 0.0, 0.0, 1.0), through * color.rgb);
}
