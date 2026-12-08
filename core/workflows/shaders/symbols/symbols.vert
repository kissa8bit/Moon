#version 450
#extension GL_GOOGLE_include_directive : require

#include "symbols.glsl"

layout(location = 0) out vec2 outLocal;

// A rectangle around the line, in the local XY plane of the object.
void main()
{
    const vec2 halfSize = 0.5 * vec2(lineWidth(), symbols.height);
    outLocal = squareCorner(gl_VertexIndex) * halfSize;
    gl_Position = global.proj * global.view * symbols.matrix * vec4(outLocal, 0.0, 1.0);
}
