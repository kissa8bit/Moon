#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitive.glsl"

// must match RingModel::segments
#define RING_SEGMENTS 128

layout(location = 0) out vec3 outRadial;
layout(location = 1) out vec3 outAxis;
layout(location = 2) out float outAcross; // -1 on the inner edge, +1 on the outer one
layout(location = 3) out float outAngle;  // around the ring axis

void main()
{
    const float radius = object.shape.x;
    const float tube = object.shape.y;
    const float gap = object.shape.z;

    // two triangles per segment, counter-clockwise when seen from +Z: x - along the arc, y - across the band
    const ivec2 corners[6] = ivec2[](
        ivec2(0, 0), ivec2(0, 1), ivec2(1, 1),
        ivec2(0, 0), ivec2(1, 1), ivec2(1, 0));
    const ivec2 corner = corners[gl_VertexIndex % 6];
    const int segment = gl_VertexIndex / 6;

    const float arc = 2.0 * (pi - gap);
    const float angle = gap + arc * float(segment + corner.x) / float(RING_SEGMENTS);
    const float across = corner.y == 0 ? -1.0 : 1.0;

    const vec3 radial = vec3(cos(angle), sin(angle), 0.0);
    const vec4 position = object.matrix * vec4((radius + across * tube) * radial, 1.0);

    const mat3 model = mat3(object.matrix);
    outRadial = model * radial;
    outAxis = model * vec3(0.0, 0.0, 1.0);
    outAcross = across;
    outAngle = angle;

    gl_Position = global.proj * global.view * position;
}
