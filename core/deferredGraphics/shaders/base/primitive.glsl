#ifndef BASE_PRIMITIVE
#define BASE_PRIMITIVE

// Declarations shared by the analytic primitive shaders (implementations::PrimitiveObject, models::ShapeModel):
// the camera at set 0, the object at set 2, the material in the push constant.

#include "../../../workflows/shaders/__methods__/defines.glsl"

layout(set = 0, binding = 0) uniform GlobalBuffer
{
    mat4 view;
    mat4 proj;
} global;

layout (set = 2, binding = 0) uniform ObjectBuffer
{
    mat4 matrix;
    vec4 constColor;
    vec4 colorFactor;
    vec4 bloomColor;
    vec4 bloomFactor;
    vec4 outliningColor;
    float width;
    vec4 shape;
    float seed;
    float patternAngle;
    float patternDepth;
    vec4 accent;
} object;

// must match interfaces::PrimitivePushConstant
layout (push_constant) uniform PC {
    vec4 baseColor;
    vec4 wearColor;
    float metallic;
    float roughness;
    uint pattern;
    float patternScale;
    float bumpStrength;
    float patternContrast;
    float wearAmount;
    float wearScale;
    float wearRoughness;
    float wearMetallic;
    float wearBump;
    float wearGrain;
    float glowWidth;
    float glowPaint;
    uint number;
} pc;

vec3 eyePosition() {
    return -transpose(mat3(global.view)) * global.view[3].xyz;
}

// rotation of the object without its scale
mat3 objectRotation() {
    return mat3(normalize(object.matrix[0].xyz), normalize(object.matrix[1].xyz), normalize(object.matrix[2].xyz));
}

#endif
