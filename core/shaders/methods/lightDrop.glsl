#ifndef LIGHT_DROP_GLSL
#define LIGHT_DROP_GLSL

#include "shaders/methods/constants.glsl"

float lightDrop(const float distance) {
    return pow(distance, 2);
}

// How much of the light goes towards the position: all of it up to the inner cone, then less by the cosine of the angle from
// the axis, down to nothing at the edge of the spot (the falloff of KHR_lights_punctual, where the exponent is 2).
// innerFraction : [0, 1] — the inner cone, in fractions of the radius of the spot (0 = no inner cone, 1 = the full spot)
// exponent      : how sharp the falloff is, with 0 there is none
// type          : SPOT_LIGHTING_TYPE_CIRCLE — an ellipse matching the frustum
//                 SPOT_LIGHTING_TYPE_SQUARE — a rectangle matching the frustum
float cosineOf(const float tangent) {
    return inversesqrt(1.0 + tangent * tangent);
}

float lightDistribusion(const in vec3 position, const in mat4 lightProjMatrix, const in mat4 lightViewMatrix, float innerFraction, float exponent, uint type) {
    if(exponent <= 0.0) {
        return 1.0;
    }
    const vec3 local = (lightViewMatrix * vec4(position, 1.0)).xyz;
    const vec2 slope = local.xy / local.z;
    const vec2 uv = slope * vec2(lightProjMatrix[0][0], lightProjMatrix[1][1]);
    const float dist = (type == SPOT_LIGHTING_TYPE_CIRCLE) ? length(uv) : max(abs(uv.x), abs(uv.y));
    if(dist <= innerFraction) {
        return 1.0;
    }
    // the edge of the spot on the same side of the axis
    const float edge = length(slope) / dist;
    const float outer = cosineOf(edge);
    const float inner = cosineOf(innerFraction * edge);
    return pow(clamp((cosineOf(length(slope)) - outer) / max(inner - outer, 1e-5), 0.0, 1.0), exponent);
}

#endif
