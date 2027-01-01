#ifndef OVERLAY_GLSL
#define OVERLAY_GLSL

// Shared by the shaders of the overlay (workflows::OverlayGraphics): the set 0 is of the scene, the set 1 -
// the depth of the scene, then the images it reads. The sets from 2 on are of what it draws.

#include "shaders/interfaces/scene.glsl"

// two triangles of a square from -1 to 1, counter-clockwise when seen from +Z
vec2 squareCorner(const in int vertexIndex) {
    const vec2 corners[6] = vec2[](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    return corners[vertexIndex];
}

#endif
