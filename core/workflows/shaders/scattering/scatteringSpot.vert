#version 450

#include "../__methods__/defines.glsl"
#include "../__methods__/geometricFunctions.glsl"

layout(set = 0, binding = 0) uniform GlobalUniformBuffer
{
    mat4 view;
    mat4 proj;
} global;

layout(set = 4, binding = 0) uniform LightBufferObject
{
    mat4 proj;
    mat4 view;
    vec4 color;
    vec4 prop;
}light;

vec3 vertex[5];
PYRAMID_INDICES

void main()
{
    const int index = pyramid_indices[gl_VertexIndex];
    const vec3 pos = getPyramidVertex(light.proj, light.view, index);

    gl_Position = global.proj * global.view * vec4(pos, 1.0f);
}
