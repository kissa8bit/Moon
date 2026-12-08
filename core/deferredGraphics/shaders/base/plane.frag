#version 450
#extension GL_GOOGLE_include_directive : require

#include "primitiveOutput.glsl"

layout(location = 0) in vec2 inLocal;

void main()
{
    const mat3 rotation = objectRotation();

    SurfacePoint point;
    point.position = vec3(inLocal, 0.0);
    point.normal = rotation[2];
    point.frame = mat3(rotation[0], rotation[1], vec3(0.0));
    point.cylinder = 0.0;

    writeGBuffer(evaluateSurface(point));
}
