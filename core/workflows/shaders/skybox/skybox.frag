#version 450

#include "../__methods__/defines.glsl"
#include "../__methods__/colorFunctions.glsl"
#include "../__methods__/medium.glsl"

layout(set = 1, binding = 1)	uniform samplerCube samplerCubeMap;

layout(set = 2, binding = 0) uniform MediumBufferObject {
    Medium medium;
};

layout(location = 0) in vec3 inUVW;
layout(location = 1) in vec4 constColor;
layout(location = 2) in vec4 colorFactor;
layout(location = 3) in vec3 eyeRay;
layout(location = 4) in vec3 eye;

layout(location = 0) out vec4 outBaseColor;
layout(location = 1) out vec4 outBloomColor;

void main()
{
    outBaseColor = colorFactor * texture(samplerCubeMap, inUVW) + constColor;
    outBloomColor = (checkBrightness(outBaseColor)) ? outBaseColor : vec4(0.0f);

    // the light the air scatters over it the lights add in their passes
    const float through = throughMedium(medium, eye, normalize(eyeRay), -1.0);
    outBaseColor.rgb *= through;
    outBloomColor.rgb *= through;
}
