#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitiveOutput.glsl"

layout(location = 0) in vec3 inRadial;
layout(location = 1) in vec3 inAxis;
layout(location = 2) in float inAcross;
layout(location = 3) in float inAngle;
layout(location = 4) in float inAlong;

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
    // a rounded end is a quarter of a ball, the band the upper half of a tube
    const float along = clamp(inAlong, 0.0, 1.0);
    const float up = sqrt(max(1.0 - across * across - along * along, 0.0));
    // towards the tip of the end: away from the middle of the arc, which is opposite to the gap
    const vec3 tangent = normalize(cross(inAxis, inRadial));
    const vec3 towardsTip = inAngle < pi ? -tangent : tangent;
    const float patternRadius = object.shape.w > 0.0 ? object.shape.w : object.shape.x;
    const mat3 rotation = objectRotation();

    // The pattern lies in the plane of the ring. With a pattern depth the ring is a layer of a block instead:
    // its pattern is taken from a cylinder of the pattern radius, the width of the tube goes along the depth.
    const float outwards = across * object.shape.y;
    const vec2 around = vec2(cos(inAngle), sin(inAngle));

    SurfacePoint point;
    point.position = object.patternDepth > 0.0
        ? vec3(patternRadius * around, object.patternDepth + outwards)
        : vec3((patternRadius + outwards) * around, 0.0);
    point.normal = normalize(across * normalize(inRadial) + along * towardsTip + up * normalize(inAxis));
    point.frame = mat3(rotation[0], rotation[1], vec3(0.0)); // the relief is only drawn in the plane of the ring
    point.cylinder = object.patternDepth > 0.0 ? patternRadius : 0.0;

    // the accent colour glows along the whole ring, the brightest on the crest as the ends
    writeGBuffer(evaluateSurface(point), gapGlow(up), mix(0.3, 1.0, up) * object.accent.rgb);
}
