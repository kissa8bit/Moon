#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitive.glsl"

layout(location = 0) out vec3 outPosition;
layout(location = 1) flat out vec3 outCenter;
layout(location = 2) flat out float outRadius;

void main()
{
    const vec3 center = object.matrix[3].xyz;
    const float radius = object.shape.x * length(object.matrix[0].xyz);

    const vec3 toCenter = center - eyePosition();
    const float dist = length(toCenter);
    const vec3 forward = toCenter / dist;
    const vec3 cameraUp = vec3(global.view[0][1], global.view[1][1], global.view[2][1]);
    const vec3 right = normalize(cross(forward, cameraUp));
    const vec3 up = cross(right, forward);

    // A quad touching the nearest point of the sphere and covering its silhouette cone,
    // so every ray hit is behind the quad (see depth_greater in the fragment shader).
    const float halfSize = (dist - radius) * radius / sqrt(max(dist * dist - radius * radius, 1e-6));

    const vec2 corners[6] = vec2[](
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
    const vec2 corner = corners[gl_VertexIndex];

    outPosition = center - radius * forward + halfSize * (corner.x * right + corner.y * up);
    outCenter = center;
    outRadius = radius;

    gl_Position = global.proj * global.view * vec4(outPosition, 1.0);
}
