#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitive.glsl"

layout(location = 0) out vec2 outLocal;

void main()
{
    // two triangles, counter-clockwise when seen from +Z
    const vec2 corners[6] = vec2[](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));

    outLocal = corners[gl_VertexIndex] * object.shape.xy;
    gl_Position = global.proj * global.view * object.matrix * vec4(outLocal, 0.0, 1.0);
}
