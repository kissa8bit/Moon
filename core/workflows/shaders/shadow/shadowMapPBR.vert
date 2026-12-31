#version 450

#define INSTANCE_SET 2
#include "../__methods__/instance.glsl"

layout(set = 0, binding = 0) uniform LightBufferObject
{
    mat4 proj;
    mat4 view;
    vec4 lightColor;
    vec4 lightProp;
}light;

layout (set = 1, binding = 0) uniform LocalUniformBuffer
{
    mat4 matrix;
} local;

layout(location = 0)	in  vec3 inPosition;
layout(location = 1)	in  vec3 inNormal;
layout(location = 2)	in  vec2 inUV0;
layout(location = 3)	in  vec2 inUV1;
layout(location = 4)	in  vec4 inTangent;

void main()
{
    mat4 model = local.matrix * nodeMatrix();

    gl_Position = light.proj * light.view * model * vec4(inPosition, 1.0);
}
