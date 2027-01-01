#version 450

#include "shaders/interfaces/shadowPass.glsl"
#include "shaders/interfaces/object.glsl"
#include "../__methods__/instance.glsl"

layout(location = 0)	in  vec3 inPosition;
layout(location = 1)	in  vec3 inNormal;
layout(location = 2)	in  vec2 inUV0;
layout(location = 3)	in  vec2 inUV1;
layout(location = 4)	in  vec4 inTangent;

void main()
{
    mat4 model = object.matrix * nodeMatrix();

    gl_Position = light.proj * light.view * model * vec4(inPosition, 1.0);
}
