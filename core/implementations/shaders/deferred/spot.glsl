#include "shaders/methods/lightDrop.glsl"
#include "shaders/methods/pbr.glsl"
#include "shaders/methods/shadow.glsl"
#include "shaders/methods/geometry.glsl"
#include "shaders/methods/constants.glsl"
#include "shaders/methods/medium.glsl"

#ifndef SPOT_LIGHTING_BASE
#define SPOT_LIGHTING_BASE

layout(set = 2, binding = 0) uniform LightBufferObject {
    mat4 proj;
    mat4 view;
    vec4 color;
    vec4 prop;
} light;

layout(constant_id = 0) const int scattering = SCATTERING_OFF;

layout(push_constant) uniform PC {
    int scatteringSteps;
} pc;

bool outsideSpot(const in mat4 proj, const in uint type, const in vec4 localPosition) {
    // Project x and y using the projection matrix elements, which encode both fov and aspect.
    // At the frustum boundary, |ex| and |ey| equal -localPosition.z (nz).
    const float nz = -localPosition.z;
    const float ex = localPosition.x * proj[0][0];
    const float ey = localPosition.y * proj[1][1];

    switch(type) {
        case SPOT_LIGHTING_TYPE_CIRCLE: {
            return sqrt(ex * ex + ey * ey) >= nz;
        }
        case SPOT_LIGHTING_TYPE_SQUARE: {
            return abs(ex) >= nz || abs(ey) >= nz;
        }
        default: {
            break;
        }
    }
    return true;
}

vec4 calcLight(
    const in vec3 position,
    const in vec3 normal,
    const in float packedParams,
    const in vec4 color,
    const in vec4 eyePosition,
    sampler2D shadowMap,
    sampler2D lightTexture,
    uint type)
{
    if(checkZeroNormal(normal)) {
        return vec4(0.0f);
    }

    const vec4 localPosition = light.view * vec4(position, 1.0);
    if(outsideSpot(light.proj, type, localPosition)){
        return vec4(0.0f);
    }

    const vec3 ndcCoords = normalizedCoords(light.proj, localPosition);
    const float shadowFactor = calcShadowFactor(light.proj, shadowMap, ndcCoords);

    const vec4 lightTextureColor = texture(lightTexture, ndcCoords.xy);
    const vec4 lightColor = vec4(max(light.color, lightTextureColor).xyz, 1.0);

    vec3 lightPosition = viewPosition(light.view);
    const vec4 pbrColor = pbr(position, normal, packedParams, color, eyePosition, lightColor, lightPosition);

    const float distribusion = lightDistribusion(position, light.proj, light.view, light.prop.x, light.prop.y, type);

    const float lightDropFactor = light.prop.w;
    const float lightDrop = lightDrop(max(lightDropFactor, 0.01) * max(length(lightPosition - position), 0.01));

    const float lightPowerFactor = light.prop.z;
    const float lightPower = shadowFactor * lightPowerFactor * distribusion / lightDrop;

    return vec4(lightPower * pbrColor.xyz, pbrColor.a);
}

// leaves where at + change * way > 0
vec2 cutPart(const in vec2 part, const in float at, const in float change) {
    if (change == 0.0) return at > 0.0 ? part : NO_PART;
    const float end = -at / change;
    return change > 0.0 ? vec2(max(part.x, end), part.y) : vec2(part.x, min(part.y, end));
}

// The same volume as outsideSpot has, up to the far plane; the eye and the ray in the view space of the light.
vec2 partInSpot(const in mat4 proj, const in uint type, const in vec3 eye, const in vec3 ray) {
    // z goes forward from the light, at the edge of the spot x and y are equal to it
    const vec3 scale = vec3(proj[0][0], proj[1][1], -1.0);
    const vec3 e = scale * eye;
    const vec3 r = scale * ray;

    vec2 part = vec2(-1e10, 1e10);
    part = cutPart(part, e.z, r.z);
    part = cutPart(part, getFar(proj) - e.z, -r.z);

    if (type == SPOT_LIGHTING_TYPE_SQUARE) {
        part = cutPart(part, e.z - e.x, r.z - r.x);
        part = cutPart(part, e.z + e.x, r.z + r.x);
        part = cutPart(part, e.z - e.y, r.z - r.y);
        return cutPart(part, e.z + e.y, r.z + r.y);
    }

    // z^2 - x^2 - y^2 = a t^2 + 2 b t + c > 0
    float a = r.z * r.z - dot(r.xy, r.xy);
    if (abs(a) < 1e-7) a = -1e-7;
    const float b = e.z * r.z - dot(e.xy, r.xy);
    const float c = e.z * e.z - dot(e.xy, e.xy);
    const float d = b * b - a * c;
    if (d <= 0.0) return NO_PART;
    const float q = -(b + (b < 0.0 ? -sqrt(d) : sqrt(d)));
    const vec2 roots = vec2(min(q / a, c / q), max(q / a, c / q));
    // across the cone it is between the roots, along the cone - beyond one of them, on the side it shines to
    if (a < 0.0) return vec2(max(part.x, roots.x), min(part.y, roots.y));
    return r.z > 0.0 ? vec2(max(part.x, roots.y), part.y) : vec2(part.x, min(part.y, roots.x));
}

// The integrals of min(peak * (1 - x^2), 1)^exponent over x from 0, see lightMiddles, x in [-1, 1].
vec3 beamSums(const in float x, const in float peak, const in float exponent) {
    const float u = min(abs(x), 1.0);
    // the light is full up to here, then it fades; how bright it is at the ends of the fading part
    const float full = min(u, sqrt(max(1.0 - 1.0 / max(peak, 1.0), 0.0)));
    const float from = min(peak, 1.0);
    const float to = min(peak * (1.0 - u * u), 1.0);
    const float powered = pow(from, exponent + 1.0) - pow(to, exponent + 1.0);

    float fading = 0.0;
    if (pow(peak, exponent) < 1e3) {
        // by parts from each whole power to the next one, a fraction is between two of them
        float lower = 0.0, upper = u - full;
        float fromPower = full, toPower = u;
        for (float power = 1.0; power <= floor(exponent) + 1.0; ++power) {
            fromPower *= from;
            toPower *= to;
            lower = upper;
            upper = (toPower - fromPower + 2.0 * power * peak * lower) / (2.0 * power + 1.0);
        }
        fading = lower * pow(clamp(upper / max(lower, 1e-30), 1e-6, 1.0), fract(exponent));
    } else {
        // the light fades so fast that x is the same all the way, and by parts the precision would be lost
        fading = powered / ((exponent + 1.0) * peak * max(u + full, 1e-6));
    }
    const float ends = full * pow(from, exponent + 1.0) - u * pow(to, exponent + 1.0);
    return vec3(
        sign(x) * (full + fading),
        0.5 * full * full + powered / (2.0 * (exponent + 1.0) * peak),
        sign(x) * (full * full * full / 3.0 + (peak * fading + ends) / ((2.0 * exponent + 3.0) * peak))
    );
}

vec3 airLightColor(const in vec3 position, sampler2D lightTexture) {
    const vec3 ndcCoords = normalizedCoords(light.proj, light.view * vec4(position, 1.0));
    return max(light.color, textureLod(lightTexture, ndcCoords.xy, 0.0)).rgb;
}

// Of a round cone. Along the ray the cosine of the angle from the axis is top * cos(angle - turn), and lightDistribusion
// comes to beamSums, where x = sin((angle - turn) / 2) / edge.
vec3 roundSpotAir(const in Medium medium, const in vec3 eye, const in vec3 ray, const in LitAir air, sampler2D lightTexture) {
    const vec3 axis = -vec3(light.view[0][2], light.view[1][2], light.view[2][2]);
    const vec3 toNearest = eye + air.nearest * ray - viewPosition(light.view);
    const vec2 along = vec2(dot(toNearest, axis) / max(length(toNearest), 1e-6), dot(ray, axis));
    const float top = length(along);
    const float turn = atan(along.y, along.x);

    const float tangent = 1.0 / light.proj[0][0];
    const float outer = cosineOf(tangent);
    const float inner = cosineOf(light.prop.x * tangent);
    if (top <= outer) return vec3(0.0);

    const float exponent = max(light.prop.y, 0.0);
    const float peak = (top - outer) / max(inner - outer, 1e-5);
    const float edge = sqrt(0.5 * (top - outer) / top);
    const vec2 ends = clamp(sin(0.5 * (air.angles - turn)) / edge, -1.0, 1.0);
    const vec3 sums = beamSums(ends.y, peak, exponent) - beamSums(ends.x, peak, exponent);
    if (sums.x <= 0.0) return vec3(0.0);

    const vec2 halves = edge * lightMiddles(sums, ends);
    const vec2 angles = turn + 2.0 * asin(halves);
    const vec2 stretch = 2.0 * edge * inversesqrt(1.0 - halves * halves);   // of the angle by x
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 2; ++i) {
        const float place = airPlace(air, angles[i]);
        sum += 0.5 * stretch[i] * mediumScatter(medium, eye, ray, place) * airLightColor(eye + place * ray, lightTexture);
    }
    return sums.x / air.aside * sum;
}

bool isInShadow(const in vec3 position, sampler2D shadowMap) {
    const vec3 ndcCoords = normalizedCoords(light.proj, light.view * vec4(position, 1.0));
    return ndcCoords.z >= textureLod(shadowMap, ndcCoords.xy, 0.0).x;
}

// Of any spot: gathered at some places, even in the angle. The traced one asks the shadow map at each.
vec3 spotAir(const in Medium medium, const in vec3 eye, const in vec3 ray, const in LitAir air, sampler2D shadowMap, sampler2D lightTexture, uint type) {
    const bool traced = scattering == SCATTERING_TRACED;
    const int places = traced ? pc.scatteringSteps : 8;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < places; ++i) {
        const float place = airPlace(air, mix(air.angles.x, air.angles.y, (float(i) + 0.5) / float(places)));
        const vec3 position = eye + place * ray;
        if (traced && isInShadow(position, shadowMap)) continue;
        const float distribusion = lightDistribusion(position, light.proj, light.view, light.prop.x, light.prop.y, type);
        sum += distribusion * mediumScatter(medium, eye, ray, place) * airLightColor(position, lightTexture);
    }
    return (air.angles.y - air.angles.x) / (air.aside * float(places)) * sum;
}

// The light the air scatters on the way of the ray. Unless it is traced, as if nothing cast shadows in it.
vec3 calcLightAir(const in Medium medium, const in vec3 eye, const in vec3 ray, const in float way, sampler2D shadowMap, sampler2D lightTexture, uint type) {
    if (scattering == SCATTERING_OFF) return vec3(0.0);

    const vec2 part = partInSpot(light.proj, type, (light.view * vec4(eye, 1.0)).xyz, mat3(light.view) * ray);
    const LitAir air = litAir(viewPosition(light.view) - eye, ray, part, way);
    if (air.angles.x >= air.angles.y) return vec3(0.0);

    const bool isRound = type == SPOT_LIGHTING_TYPE_CIRCLE && light.proj[0][0] == abs(light.proj[1][1]);
    const vec3 sum = isRound && scattering == SCATTERING_SIMPLE
        ? roundSpotAir(medium, eye, ray, air, lightTexture)
        : spotAir(medium, eye, ray, air, shadowMap, lightTexture, type);
    return sum * light.prop.z / lightDrop(max(light.prop.w, 0.01)) * medium.color.rgb;
}

#endif
