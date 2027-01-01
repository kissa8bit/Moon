#ifndef MEDIUM_GLSL
#define MEDIUM_GLSL

#include "shaders/methods/constants.glsl"

// see implementations::Medium
struct Medium {
    vec4 color;
    vec3 up;
    float density;
    float base;
    float height;
    float reach;
};

float mediumFalloff(const in Medium medium) {
    return medium.height > 0.0 ? 1.0 / medium.height : 0.0;
}

float mediumDensity(const in Medium medium, const in vec3 position) {
    return medium.density * exp(-mediumFalloff(medium) * (dot(position, medium.up) - medium.base));
}

// How much of the light the medium lets through on the way of the ray, a unit vector, from the eye; without an end if the
// way is below zero. The integral of the density along it is exact.
float throughMedium(const in Medium medium, const in vec3 eye, const in vec3 ray, float way) {
    if (medium.density <= 0.0) return 1.0;
    if (medium.reach > 0.0) way = way < 0.0 ? medium.reach : min(way, medium.reach);

    const float falloff = mediumFalloff(medium);
    const float density = mediumDensity(medium, eye);
    const float slope = falloff * dot(ray, medium.up);    // the density changes along the ray as exp(-slope * way)
    if (way < 0.0) {
        return slope > 0.0 ? exp(-density / slope) : 0.0;
    }
    const float change = slope * way;
    const float depth = abs(change) < 1e-3 ? way * (1.0 - 0.5 * change) : (1.0 - exp(-change)) / slope;
    return exp(-density * depth);
}

// The share of the scattered light that goes towards the eye, per steradian: it goes evenly to all sides.
const float MEDIUM_PHASE = 1.0 / (4.0 * pi);

// The way to what the pixel shows, for throughMedium: the sky, drawn at the far end of the view or not drawn, has no end.
float mediumWay(const in float depth, const in float way) {
    return depth >= 1.0 - 1e-5 ? -1.0 : way;
}

// The part of a ray inside a volume: from x to y along it, there is none if x is not less than y.
const vec2 NO_PART = vec2(0.0);

// The air on a part of the ray lit by a near light. A place of the ray is given by the angle it is seen at from the light,
// from the nearest place: the light fades as 1 / d^2, and the integral of it over the way is that over the angle / aside.
struct LitAir {
    float nearest;  // where along the ray the light is the nearest
    float aside;    // how far from the ray it is
    vec2 angles;    // the ends of the part
};

// The part is as above, the way - as mediumWay does.
LitAir litAir(const in vec3 toLight, const in vec3 ray, const in vec2 part, const in float way) {
    const vec2 seen = vec2(max(part.x, 0.0), way < 0.0 ? part.y : min(part.y, way));
    LitAir air;
    air.nearest = dot(toLight, ray);
    air.aside = max(length(toLight - air.nearest * ray), 0.01);
    air.angles = seen.x < seen.y ? atan((seen - air.nearest) / air.aside) : vec2(0.0);
    return air;
}

float airPlace(const in LitAir air, const in float angle) {
    return air.nearest + air.aside * tan(angle);
}

// What changes slowly along the part, as the medium does, is taken at two places that halve the light: they have the same
// middle and spread as all of it. The sums are the integrals of the light, of the light * x and of the light * x^2.
vec2 lightMiddles(const in vec3 sums, const in vec2 ends) {
    const float middle = sums.y / sums.x;
    const float spread = sqrt(max(sums.z / sums.x - middle * middle, 0.0));
    return clamp(middle + spread * vec2(-1.0, 1.0), ends.x, ends.y);
}

// How much of the light that comes to a place of the ray gets to the eye from a unit of the length there.
float mediumScatter(const in Medium medium, const in vec3 eye, const in vec3 ray, const in float place) {
    return mediumDensity(medium, eye + place * ray) * throughMedium(medium, eye, ray, place) * MEDIUM_PHASE;
}

#endif
