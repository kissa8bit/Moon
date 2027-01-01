#version 450

#include "shaders/interfaces/shadowPass.glsl"
#include "shaders/interfaces/object.glsl"
#include "../__methods__/instance.glsl"

layout(location = 0)	in  vec3 inPosition;
layout(location = 1)	in  vec3 inNormal;
layout(location = 2)	in  vec2 inUV0;
layout(location = 3)	in  vec2 inUV1;
layout(location = 4)	in  vec4 inJoint0;
layout(location = 5)	in  vec4 inWeight0;
layout(location = 6)	in  vec4 inTangent;

void main()
{
    mat4 model = object.matrix * nodeMatrix(inJoint0, inWeight0);

    vec3 morphedPosition = inPosition;
    vec3 morphedNormal = inNormal;
    morph(morphedPosition, morphedNormal);

    gl_Position = light.proj * light.view * model * vec4(morphedPosition, 1.0);
}
