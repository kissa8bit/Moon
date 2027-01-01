#ifndef INSTANCE_GLSL
#define INSTANCE_GLSL

// What the vertex shaders take of an instance of a model, see models::InstanceData. Its set is the next after that of the object.

#include "shaders/interfaces/object.glsl"

#define INSTANCE_SET (OBJECT_SET + 1)

layout (set = INSTANCE_SET, binding = 0) readonly buffer Matrices { mat4 matrices[]; };
layout (set = INSTANCE_SET, binding = 1) readonly buffer Weights { float weights[]; };
layout (set = INSTANCE_SET, binding = 2) readonly buffer MorphDeltas { vec4 morphDeltas[]; };   // of the position and the normal for each target of each vertex

// models::Primitive::Constants
layout (push_constant) uniform PrimitiveConstants {
    layout (offset = 112) uint firstMatrix;     // the material is before it
    uint firstWeight;
    uint firstDelta;
    uint targetCount;
} primitive;

mat4 nodeMatrix() {
    return matrices[primitive.firstMatrix];
}

// a vertex without joints has -1 in them
mat4 nodeMatrix(const in vec4 joints, const in vec4 jointWeights) {
    if (joints.x == -1.0 || joints.y == -1.0 || joints.z == -1.0 || joints.w == -1.0) return nodeMatrix();

    return jointWeights.x * matrices[primitive.firstMatrix + uint(joints.x)] +
           jointWeights.y * matrices[primitive.firstMatrix + uint(joints.y)] +
           jointWeights.z * matrices[primitive.firstMatrix + uint(joints.z)] +
           jointWeights.w * matrices[primitive.firstMatrix + uint(joints.w)];
}

void morph(inout vec3 position, inout vec3 normal) {
    if (primitive.targetCount == 0) return;

    const uint first = primitive.firstDelta + 2 * primitive.targetCount * uint(gl_VertexIndex);
    for (uint i = 0; i < primitive.targetCount; i++) {
        const float weight = weights[primitive.firstWeight + i];
        if (weight == 0.0) continue;
        position += weight * morphDeltas[first + 2 * i].xyz;
        normal += weight * morphDeltas[first + 2 * i + 1].xyz;
    }
    normal = normalize(normal);
}

#endif
