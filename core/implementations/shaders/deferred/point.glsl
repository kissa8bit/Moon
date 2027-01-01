#include "shaders/methods/lightDrop.glsl"
#include "shaders/methods/pbr.glsl"
#include "shaders/methods/geometry.glsl"
#include "shaders/methods/medium.glsl"

#ifndef POINT_LIGHTING_BASE
#define POINT_LIGHTING_BASE

layout(set = 2, binding = 0) uniform LightBufferObject {
    vec4 position;
    vec4 color;
    vec4 prop;  // x=radius, y=powerFactor, z=dropFactor, w=unused
} light;

// fades to nothing at the radius
float calcWindow(const in float dist) {
    const float t = clamp(dist / max(light.prop.x, 0.001), 0.0, 1.0);
    return pow(1.0 - t * t, 2.0);
}

vec4 calcPointLight(
    const in vec3 position,
    const in vec3 normal,
    const in float packedParams,
    const in vec4 color,
    const in vec4 eyePosition)
{
    if(checkZeroNormal(normal)) {
        return vec4(0.0f);
    }

    const float dist = length(position - light.position.xyz);
    const float window = calcWindow(dist);
    if(window <= 0.0) {
        return vec4(0.0f);
    }

    const vec3 lightPosition = light.position.xyz;
    const vec4 pbrColor = pbr(position, normal, packedParams, color, eyePosition, light.color, lightPosition);

    const float lightDropFactor = light.prop.z;
    const float lightDrop = lightDrop(max(lightDropFactor, 0.01) * max(dist, 0.01));

    const float lightPowerFactor = light.prop.y;
    const float lightPower = lightPowerFactor * window / lightDrop;

    return vec4(lightPower * pbrColor.xyz, pbrColor.a);
}

// The part inside a sphere around the origin.
vec2 partInSphere(const in float radius, const in vec3 eye, const in vec3 ray) {
    const float middle = -dot(eye, ray);
    const float half2 = radius * radius - (dot(eye, eye) - middle * middle);
    return half2 > 0.0 ? middle + sqrt(half2) * vec2(-1.0, 1.0) : NO_PART;
}

// The integrals of the window (1 - d^2 / radius^2)^2 over the angle from 0, see lightMiddles, x is the sine of the angle.
// d = aside / cos(angle), edge = aside / radius
vec3 windowSums(const in float angle, const in float edge) {
    const float s = sin(angle), c = cos(angle), t = s / c;
    const float e2 = edge * edge, e4 = e2 * e2;
    return vec3(
        angle - 2.0 * e2 * t + e4 * (t + t * t * t / 3.0),
        1.0 - c - 2.0 * e2 * (1.0 / c - 1.0) + e4 * (1.0 / (c * c * c) - 1.0) / 3.0,
        0.5 * (angle - s * c) - 2.0 * e2 * (t - angle) + e4 * t * t * t / 3.0
    );
}

// The light the air scatters on the way of the ray, as if nothing cast shadows in it.
vec3 calcPointLightAir(const in Medium medium, const in vec3 eye, const in vec3 ray, const in float way) {
    const vec3 toLight = light.position.xyz - eye;
    const LitAir air = litAir(toLight, ray, partInSphere(light.prop.x, -toLight, ray), way);
    const float edge = air.aside / light.prop.x;
    const vec3 sums = windowSums(air.angles.y, edge) - windowSums(air.angles.x, edge);
    if (sums.x <= 0.0) return vec3(0.0);

    const vec2 angles = asin(lightMiddles(sums, sin(air.angles)));
    const float scatter = 0.5 * (mediumScatter(medium, eye, ray, airPlace(air, angles.x)) + mediumScatter(medium, eye, ray, airPlace(air, angles.y)));
    return sums.x / air.aside * scatter * light.prop.y / lightDrop(max(light.prop.z, 0.01)) * light.color.rgb * medium.color.rgb;
}

#endif
