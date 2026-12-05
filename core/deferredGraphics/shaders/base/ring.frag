#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitiveOutput.glsl"

layout(location = 0) in vec3 inRadial;
layout(location = 1) in vec3 inAxis;
layout(location = 2) in float inAcross;
layout(location = 3) in float inAngle;

// fades out along pc.glowWidth from both ends of the gap, 1 everywhere when the width is not set;
// up - height of the tube profile, the glow is the brightest on its crest
float gapGlow(const in float up) {
    if (pc.glowWidth <= 0.0) {
        return 1.0;
    }
    const float gap = object.shape.z;
    const float distanceToGap = object.shape.x * min(inAngle - gap, 2.0 * pi - gap - inAngle);
    const float softness = max(0.75 * pc.glowWidth, fwidth(distanceToGap));
    return mix(0.3, 1.0, up) * (1.0 - smoothstep(pc.glowWidth - softness, pc.glowWidth, distanceToGap));
}

void main()
{
    const float across = clamp(inAcross, -1.0, 1.0);
    const float up = sqrt(max(1.0 - across * across, 0.0));
    const float patternRadius = object.shape.w > 0.0 ? object.shape.w : object.shape.x;
    const mat3 rotation = objectRotation();

    SurfacePoint point;
    point.position = vec3((patternRadius + across * object.shape.y) * vec2(cos(inAngle), sin(inAngle)), 0.0);
    point.normal = normalize(across * normalize(inRadial) + up * normalize(inAxis));
    point.frame = mat3(rotation[0], rotation[1], vec3(0.0)); // the pattern lies in the plane of the ring

    writeGBuffer(evaluateSurface(point), gapGlow(up));
}
