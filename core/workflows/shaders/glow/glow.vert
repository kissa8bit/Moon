#version 450
#extension GL_GOOGLE_include_directive : require

#include "../__methods__/overlay.glsl"

// must match workflows::Glow
struct Glow {
    vec4 place;     // xyz - the centre, w - the radius
    vec4 color;     // rgb - the light, a - its share shown in the frame as it is
};

layout(std430, set = 1, binding = 1) readonly buffer Glows {
    Glow glows[];
};

layout(location = 0) out vec2 outLocal;
layout(location = 1) flat out vec4 outGlow;

// A square facing the camera around the centre of the glow, its radius along the sides.
void main()
{
    const Glow glow = glows[gl_InstanceIndex];
    const vec3 cameraRight = vec3(global.view[0][0], global.view[1][0], global.view[2][0]);
    const vec3 cameraUp = vec3(global.view[0][1], global.view[1][1], global.view[2][1]);

    outLocal = squareCorner(gl_VertexIndex);
    outGlow = glow.color;
    const vec3 position = glow.place.xyz + glow.place.w * (outLocal.x * cameraRight + outLocal.y * cameraUp);
    gl_Position = global.proj * global.view * vec4(position, 1.0);
}
