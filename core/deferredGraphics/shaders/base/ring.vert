#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitive.glsl"

// must match RingModel::segments and RingModel::capSegments
#define RING_SEGMENTS 128
#define CAP_SEGMENTS 12

layout(location = 0) out vec3 outRadial;
layout(location = 1) out vec3 outAxis;
layout(location = 2) out float outAcross; // -1 on the inner edge, +1 on the outer one
layout(location = 3) out float outAngle;  // around the ring axis
layout(location = 4) out float outAlong;  // in a rounded end: 0 where it starts, 1 at its tip; 0 elsewhere

void main()
{
    const float radius = object.shape.x;
    const float tube = object.shape.y;
    const float gap = object.shape.z;

    // The ends at the gap are rounded with half discs of the tube radius, their tips stay at the gap.
    // A whole ring has no ends: its rounded ends have no size.
    const float capAngle = gap > 0.0 ? min(tube / radius, 0.5 * (pi - gap)) : 0.0;
    const float start = gap + capAngle;
    const float arc = 2.0 * (pi - start);

    float angle;
    float across;
    float along = 0.0;
    if (gl_VertexIndex < 6 * RING_SEGMENTS) {
        // the band: two triangles per segment, counter-clockwise when seen from +Z,
        // x - along the arc, y - across the band
        const ivec2 corners[6] = ivec2[](
            ivec2(0, 0), ivec2(0, 1), ivec2(1, 1),
            ivec2(0, 0), ivec2(1, 1), ivec2(1, 0));
        const ivec2 corner = corners[gl_VertexIndex % 6];
        const int segment = gl_VertexIndex / 6;

        angle = start + arc * float(segment + corner.x) / float(RING_SEGMENTS);
        across = corner.y == 0 ? -1.0 : 1.0;
    } else {
        // the rounded ends: fans from the outer corner of the end of the band over the points of the half
        // circle, from the outer corner (0) through the tip to the inner one (CAP_SEGMENTS)
        const int index = gl_VertexIndex - 6 * RING_SEGMENTS;
        const int end = index / (3 * (CAP_SEGMENTS - 1));     // 0 - where the arc starts, 1 - where it ends
        const int triangle = (index / 3) % (CAP_SEGMENTS - 1);
        const int vertex = index % 3;
        // counter-clockwise when seen from +Z: the half circle of the first end turns clockwise, of the other
        // one counter-clockwise
        const int farther = end == 0 ? 1 : 2;   // the vertex with the farther point of the two
        const int point = vertex == 0 ? 0 : (vertex == farther ? triangle + 2 : triangle + 1);

        const float phi = pi * float(point) / float(CAP_SEGMENTS);
        // exact at the corners, so that they meet the band
        across = point == 0 ? 1.0 : (point == CAP_SEGMENTS ? -1.0 : cos(phi));
        along = (point == 0 || point == CAP_SEGMENTS) ? 0.0 : sin(phi);
        // the same as at the end of the band, the tip goes towards the gap
        angle = start + arc * float(end) + (end == 0 ? -1.0 : 1.0) * along * capAngle;
    }

    const vec3 radial = vec3(cos(angle), sin(angle), 0.0);
    const vec4 position = object.matrix * vec4((radius + across * tube) * radial, 1.0);

    const mat3 model = mat3(object.matrix);
    outRadial = model * radial;
    outAxis = model * vec3(0.0, 0.0, 1.0);
    outAcross = across;
    outAngle = angle;
    outAlong = along;

    gl_Position = global.proj * global.view * position;
}
