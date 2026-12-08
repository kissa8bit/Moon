#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitiveOutput.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 1) flat in vec3 inCenter;
layout(location = 2) flat in float inRadius;

layout(depth_greater) out float gl_FragDepth;

// brightens towards the silhouette within pc.glowWidth of it, 1 everywhere when the width is not set
float rimGlow(const in float facing) {
    if (pc.glowWidth <= 0.0) {
        return 1.0;
    }
    const float distanceToRim = inRadius * (1.0 - sqrt(max(1.0 - facing * facing, 0.0)));
    return mix(1.0, 0.15, smoothstep(0.0, pc.glowWidth, distanceToRim));
}

// the accent colour on the side facing shape.yzw, the longer the vector the narrower the patch
vec3 accentGlow(const in vec3 normal) {
    const float focus = length(object.shape.yzw);
    if (focus <= 0.0) {
        return vec3(0.0);
    }
    return object.accent.rgb * pow(max(dot(normal, object.shape.yzw / focus), 0.0), focus);
}

void main()
{
    const vec3 eye = eyePosition();
    const vec3 ray = normalize(inPosition - eye);
    const vec3 offset = eye - inCenter;

    const float b = dot(offset, ray);
    // squared distance from the centre to the ray, numerically stable form
    const vec3 closest = offset - b * ray;
    const float h = inRadius * inRadius - dot(closest, closest);

    const vec3 hit = eye + (-b - sqrt(max(h, 0.0))) * ray;
    const mat3 rotation = objectRotation();

    SurfacePoint point;
    point.position = transpose(rotation) * (hit - inCenter);
    point.normal = normalize(hit - inCenter);
    point.frame = rotation;
    point.cylinder = 0.0;
    const Surface surface = evaluateSurface(point);

    // discarded only after the surface took its screen space derivatives
    if (h < 0.0) discard;

    const vec4 clip = global.proj * global.view * vec4(hit, 1.0);
    gl_FragDepth = clip.z / clip.w;

    writeGBuffer(surface, rimGlow(max(dot(point.normal, -ray), 0.0)), accentGlow(point.normal));
}
