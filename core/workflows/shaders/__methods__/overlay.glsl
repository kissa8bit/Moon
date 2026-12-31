#ifndef METHODS_OVERLAY
#define METHODS_OVERLAY

// Shared by the shaders of the overlay (workflows::OverlayGraphics): the camera at set 0 binding 0, the depth of the scene at set 1
// binding 0, then the images it reads. The sets from 2 on are of what it draws.

layout(set = 0, binding = 0) uniform GlobalBuffer
{
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

// two triangles of a square from -1 to 1, counter-clockwise when seen from +Z
vec2 squareCorner(const in int vertexIndex) {
    const vec2 corners[6] = vec2[](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    return corners[vertexIndex];
}

#endif
