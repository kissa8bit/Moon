#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"

layout (set = 0, binding = 0) uniform UniformBuffer
{
    mat4 view;
    mat4 proj;
} camera;

layout (set = 3, binding = 0) uniform LocalUniformBuffer
{
    mat4 matrix;
    vec4 constColor;
    vec4 colorFactor;
} local;

layout(set = 3, binding = 1) uniform samplerCube samplerCubeMap;

layout(location = 0) out vec3 outUVW;
layout(location = 1) out vec4 constColor;
layout(location = 2) out vec4 colorFactor;
layout(location = 3) flat out vec3 meanColor;    // of all the sky

vec3 vertex[36] = vec3[](
    vec3(-1.0f,-1.0f,-1.0f),
    vec3(-1.0f,-1.0f, 1.0f),
    vec3(-1.0f, 1.0f, 1.0f),
    vec3( 1.0f, 1.0f,-1.0f),
    vec3(-1.0f,-1.0f,-1.0f),
    vec3(-1.0f, 1.0f,-1.0f),
    vec3( 1.0f,-1.0f, 1.0f),
    vec3(-1.0f,-1.0f,-1.0f),
    vec3( 1.0f,-1.0f,-1.0f),
    vec3( 1.0f, 1.0f,-1.0f),
    vec3( 1.0f,-1.0f,-1.0f),
    vec3(-1.0f,-1.0f,-1.0f),
    vec3(-1.0f,-1.0f,-1.0f),
    vec3(-1.0f, 1.0f, 1.0f),
    vec3(-1.0f, 1.0f,-1.0f),
    vec3( 1.0f,-1.0f, 1.0f),
    vec3(-1.0f,-1.0f, 1.0f),
    vec3(-1.0f,-1.0f,-1.0f),
    vec3(-1.0f, 1.0f, 1.0f),
    vec3(-1.0f,-1.0f, 1.0f),
    vec3( 1.0f,-1.0f, 1.0f),
    vec3( 1.0f, 1.0f, 1.0f),
    vec3( 1.0f,-1.0f,-1.0f),
    vec3( 1.0f, 1.0f,-1.0f),
    vec3( 1.0f,-1.0f,-1.0f),
    vec3( 1.0f, 1.0f, 1.0f),
    vec3( 1.0f,-1.0f, 1.0f),
    vec3( 1.0f, 1.0f, 1.0f),
    vec3( 1.0f, 1.0f,-1.0f),
    vec3(-1.0f, 1.0f,-1.0f),
    vec3( 1.0f, 1.0f, 1.0f),
    vec3(-1.0f, 1.0f,-1.0f),
    vec3(-1.0f, 1.0f, 1.0f),
    vec3( 1.0f, 1.0f, 1.0f),
    vec3(-1.0f, 1.0f, 1.0f),
    vec3( 1.0f,-1.0f, 1.0f)
);

// The least level of the cube has one texel a side, the mean of it.
vec3 meanOfSides() {
    const float least = float(textureQueryLevels(samplerCubeMap) - 1);
    const vec3 sum = textureLod(samplerCubeMap, vec3( 1.0, 0.0, 0.0), least).rgb + textureLod(samplerCubeMap, vec3(-1.0, 0.0, 0.0), least).rgb +
                     textureLod(samplerCubeMap, vec3( 0.0, 1.0, 0.0), least).rgb + textureLod(samplerCubeMap, vec3( 0.0,-1.0, 0.0), least).rgb +
                     textureLod(samplerCubeMap, vec3( 0.0, 0.0, 1.0), least).rgb + textureLod(samplerCubeMap, vec3( 0.0, 0.0,-1.0), least).rgb;
    return sum / 6.0;
}

void main()
{
    constColor = local.constColor;
    colorFactor = local.colorFactor;
    meanColor = colorFactor.rgb * meanOfSides() + constColor.rgb;

    mat4x4 cameraModel = mat4x4(1.0f);
    vec3 eyePosition = viewPosition(camera.view);
    cameraModel[3][0] = eyePosition.x;
    cameraModel[3][1] = eyePosition.y;
    cameraModel[3][2] = eyePosition.z;

    vec3 Position = vertex[gl_VertexIndex];
    outUVW = vec4(vec4(Position,1.0f)).xyz;
    gl_Position = camera.proj * camera.view * cameraModel * local.matrix * vec4(Position,1.0f);
}
