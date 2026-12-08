#ifndef BASE_SURFACE
#define BASE_SURFACE

// Procedural materials of the analytic primitives: every primitive describes a point
// on itself, evaluateSurface turns it into the surface parameters according to the material.

#include "primitive.glsl"
#include "noise.glsl"

// must match interfaces::SurfacePattern
#define PATTERN_SMOOTH 0u
#define PATTERN_GRAIN 1u
#define PATTERN_BRUSHED 2u
#define PATTERN_CRUMBS 3u
#define PATTERN_VEINED 4u

// how much longer the scratches of a brushed surface are than wide
#define BRUSH_STRETCH 32.0
// how much a stone is stretched along the direction of its veins
#define VEIN_STRETCH 3.2

struct SurfacePoint {
    vec3 position;  // pattern coordinates in object space units, they move with the object
    vec3 normal;    // geometric normal in world space
    mat3 frame;     // world space directions of the pattern axes
    // The flat patterns (brushed, crumbs) lie on the XY planes, or with a radius on the cylinder of this
    // radius around Z: there the position is on the cylinder and XY changes only along it.
    float cylinder;
};

#define TWO_PI 6.28318531

struct Surface {
    vec3 normal;
    vec3 color;
    float roughness;
    float metallic;
};

// 1 while the noise cells are bigger than a couple of pixels, 0 when they would only flicker.
float detailFade(const in vec3 cells) {
    const float footprint = max(length(dFdx(cells)), length(dFdy(cells)));
    return 1.0 - smoothstep(0.4, 0.9, footprint);
}

// Two octaves of relief: x - height, yzw - slope along the noise cells.
// lost - the part of the relief which is too small to be drawn.
vec4 relief(const in vec3 coarse, const in vec3 fine, const in vec3 offset, out float lost) {
    const float coarseFade = detailFade(coarse);
    lost = 1.0 - coarseFade;
    return coarseFade * noise(coarse + offset)
        + 0.5 * detailFade(fine) * noise(fine + offset.zxy);
}

// Widens the highlights where the normal changes faster than the pixels can show it.
float filteredRoughness(const in vec3 normal, const in float roughness) {
    const vec3 dx = dFdx(normal);
    const vec3 dy = dFdy(normal);
    const float variance = min(0.5 * (dot(dx, dx) + dot(dy, dy)), 0.18);
    return pow(clamp(pow(roughness, 4.0) + variance, 0.0, 1.0), 0.25);
}

// The patterns return the height and the slope along the pattern axes,
// both do not depend on the size of the features.
vec4 grain(const in vec3 position, const in vec3 offset, out float lost) {
    const vec3 cells = position / pc.patternScale;
    return relief(cells, 2.03 * cells, offset, lost);
}

vec4 brushed(const in vec3 position, const in float cylinder, const in vec3 offset, out float lost) {
    if (cylinder > 0.0) {
        // along the circles of the cylinder, across them is Z
        const vec3 cells = vec3(position.xy / BRUSH_STRETCH, position.z) / pc.patternScale;
        const vec4 value = relief(cells, 2.3 * cells, offset, lost);
        return vec4(value.x, value.yz / BRUSH_STRETCH, value.w);
    }
    const float radius = max(length(position.xy), 1e-5);
    const vec2 outward = position.xy / radius;
    // cells are long along the circles around the Z axis and narrow across them
    const vec3 cells = vec3(position.xy / BRUSH_STRETCH, radius) / pc.patternScale;
    const vec4 value = relief(cells, 2.3 * cells, offset, lost);
    return vec4(value.x, value.yz / BRUSH_STRETCH + value.w * outward, 0.0);
}

// faces of a chip in its own axes
const vec2 chipFaces[4] = vec2[](vec2(1.0, 0.45), vec2(-1.0, 0.3), vec2(0.15, -1.1), vec2(-0.35, 0.95));

// Chips of crushed stone scattered over the local XY plane: one per cell of a jittered grid,
// each is a quadrangle with bevelled sides and a tilted top, turned and toned at random.
// The highest chip covers the others.
// On a cylinder the grid is wrapped around it: a whole number of cells around, so there is no seam.
vec4 crumbs(const in vec3 position, const in float cylinder, const in vec3 offset, out float lost) {
    vec2 cells;
    vec3 footprint;     // changes as fast as the cells, without the jump of the angle on the cylinder
    vec3 gritCells;
    int around = 0;     // cells around the cylinder
    if (cylinder > 0.0) {
        around = max(int(round(TWO_PI * cylinder / pc.patternScale)), 1);
        const float perUnit = float(around) / (TWO_PI * cylinder);
        cells = vec2(atan(position.y, position.x) / TWO_PI * float(around), position.z / pc.patternScale + offset.y);
        footprint = vec3(position.xy * perUnit, cells.y);
        gritCells = 3.1 * position / pc.patternScale + offset;
    } else {
        cells = position.xy / pc.patternScale + offset.xy;
        footprint = vec3(cells, 0.0);
        gritCells = vec3(3.1 * cells, 0.5);
    }
    const float fade = detailFade(footprint);
    lost = 1.0 - fade;

    const ivec2 base = ivec2(floor(cells));
    float height = 0.0;
    float tone = 0.0;
    vec2 slope = vec2(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const ivec2 cell = base + ivec2(x, y);
            const ivec2 wrapped = around > 0 ? ivec2((cell.x % around + around) % around, cell.y) : cell;
            const uint hash = latticeHash(ivec3(wrapped, 0));
            const vec4 chip = unpackUnorm4x8(hash);                 // xy - centre, z - size, w - tone
            const vec4 turn = unpackSnorm4x8(hash * 2654435761u);   // xy - top tilt, zw - direction
            const float size = mix(0.35, 0.75, chip.z);
            const vec2 axis = normalize(turn.zw + vec2(1e-3, 0.0));
            const mat2 axes = mat2(axis, vec2(-axis.y, axis.x));
            const vec2 local = (cells - (vec2(cell) + 0.1 + 0.8 * chip.xy)) * axes;

            float distance = dot(chipFaces[0], local);
            vec2 face = chipFaces[0];
            for (int i = 1; i < 4; ++i) {
                const float candidate = dot(chipFaces[i], local);
                if (candidate > distance) {
                    distance = candidate;
                    face = chipFaces[i];
                }
            }

            const float top = 0.55 * size + 0.2 * dot(turn.xy, local);
            const float h = min(size - distance, top);
            if (h > height) {
                height = h;
                tone = 2.0 * chip.w - 1.0;
                slope = 0.8 * turn.xy - (size - distance < top ? axes * face : vec2(0.0));
            }
        }
    }

    // the gaps between the chips are dark, the border is as soft as one pixel
    const float cover = smoothstep(0.0, max(fwidth(height), 0.02), height);
    const float grit = noise(gritCells).x;
    const float value = mix(-1.0, 0.8 * tone + 0.2, cover) + 0.5 * grit;
    if (cylinder > 0.0) {
        // the slope along the cells: around the cylinder and along Z
        const vec2 tangent = vec2(-position.y, position.x) / max(length(position.xy), 1e-5);
        return fade * vec4(value, cover * slope.x * tangent, cover * slope.y);
    }
    return fade * vec4(value, cover * slope, 0.0);
}

// distance to the surface where the noise crosses zero, estimated with its gradient
float zeroDistance(const in vec4 value) {
    return value.x / max(length(value.yzw), 0.7);
}

// 1 along the zero lines. The width is measured in the noise cells and stays even where the noise
// is flat, lines thinner than a pixel fade instead of breaking up.
float zeroLine(const in float distance, const in float width) {
    const float drawn = max(width, fwidth(distance));
    return (width / max(drawn, 1e-5)) * (1.0 - smoothstep(0.5 * drawn, 1.5 * drawn, abs(distance)));
}

// A polished stone: x of the result - cloudiness of the stone, vein - 1 inside the veins. The veins are
// the places where a noise sampled through a warped domain crosses zero, as the cut of the stone shows them.
vec4 veined(const in vec3 position, const in vec3 offset, out float vein) {
    // the stone is stretched along a direction which crosses all three axes: the veins run diagonally
    // on the flat cuts as well as on the cylinders
    const vec3 along = vec3(0.60, 0.42, 0.68);
    const vec3 slab = position - along * dot(position, along) * (1.0 - 1.0 / VEIN_STRETCH);
    const vec3 cells = slab / pc.patternScale + offset;
    const vec2 bend = vec2(noise(0.9 * cells + 19.1).x, noise(0.9 * cells + 47.3).x);
    const float rippleFade = detailFade(3.1 * cells);
    const vec2 ripple = rippleFade * vec2(noise(3.1 * cells + 7.7).x, noise(3.1 * cells + 29.9).x);
    const vec3 warped = cells + vec3(0.9 * bend + 0.17 * ripple, 0.0);

    // the veins swell and thin out along their way
    const float swell = noise(1.7 * cells + 3.3).x;
    const float width = pc.wearAmount * max(0.9 + 1.3 * swell, 0.15);
    const float toTrunk = zeroDistance(noise(warped));
    const float trunk = zeroLine(toTrunk, width);
    const float hair = zeroLine(zeroDistance(noise(2.3 * warped + 13.7)), 0.8 * width) * smoothstep(-0.25, 0.35, bend.x);
    // small flecks of the same mineral, they gather around the main veins
    const float halo = 1.0 - smoothstep(0.0, 14.0 * width, abs(toTrunk));
    const vec3 dust = position / pc.patternScale * 25.0 + vec3(0.0, 0.0, 0.5) + offset.zxy;
    const float grains = noise(dust).x;
    const float rarity = 0.86 - 0.42 * halo; // almost none far from the veins
    const float flecks = detailFade(dust) * smoothstep(rarity, rarity + 0.04 + fwidth(grains), grains);

    vein = clamp(max(max(trunk, 0.85 * hair), flecks), 0.0, 1.0);

    // soft patches of another shade, fine mottling and a pale halo around the main veins
    const float cloud = 0.6 * noise(0.8 * warped + 61.0).x + 0.35 * detailFade(2.7 * warped) * noise(2.7 * warped).x
        + 0.3 * detailFade(0.3 * dust) * noise(0.3 * dust).x + 0.8 * halo * halo - 0.15;
    return vec4(cloud, 0.0, 0.0, 0.0);
}

// 0 on the intact surface, 1 inside the worn spots
float wearMask(const in vec3 position, const in vec3 offset) {
    if (pc.wearAmount <= 0.0) return 0.0;

    const vec3 cells = position / pc.wearScale + offset.yzx;
    float value = 0.57 * noise(cells).x
        + 0.29 * detailFade(2.1 * cells) * noise(2.1 * cells).x
        + 0.14 * detailFade(4.3 * cells) * noise(4.3 * cells).x;
    if (pc.wearGrain > 0.0) {
        const vec3 grains = position / pc.patternScale + offset.zxy;
        value += pc.wearGrain * detailFade(grains) * noise(grains).x;
    }
    const float threshold = mix(0.6, -0.6, pc.wearAmount);
    const float edge = 0.05 + fwidth(value);
    return smoothstep(threshold - edge, threshold + edge, value);
}

Surface evaluateSurface(const in SurfacePoint point) {
    // a bounded shift of the noise domain, different for every seed
    const vec3 offset = 64.0 * fract(object.seed * vec3(0.618034, 0.754878, 0.569840));
    const float turnCos = cos(object.patternAngle);
    const float turnSin = sin(object.patternAngle);
    const mat3 turn = mat3(turnCos, turnSin, 0.0, -turnSin, turnCos, 0.0, 0.0, 0.0, 1.0);
    const vec3 position = turn * point.position;
    const mat3 frame = point.frame * transpose(turn);

    // the share of the second material layer: veins of a stone or worn spots of everything else
    float wear = 0.0;
    vec4 pattern = vec4(0.0);
    float lost = 0.0;
    if (pc.pattern == PATTERN_VEINED) {
        pattern = veined(position, offset, wear);
    } else {
        wear = wearMask(position, offset);
        if (pc.pattern == PATTERN_GRAIN) {
            pattern = grain(position, offset, lost);
        } else if (pc.pattern == PATTERN_BRUSHED) {
            pattern = brushed(position, point.cylinder, offset, lost);
        } else if (pc.pattern == PATTERN_CRUMBS) {
            pattern = crumbs(position, point.cylinder, offset, lost);
        }
    }
    const float bump = pc.bumpStrength * mix(1.0, pc.wearBump, wear);
    const float variation = clamp(pc.patternContrast * pattern.x, -0.8, 0.8);

    vec3 gradient = frame * pattern.yzw;
    gradient -= dot(gradient, point.normal) * point.normal;

    Surface surface;
    surface.normal = normalize(point.normal - bump * gradient);
    // the cloudiness of a stone does not reach into its veins
    const float shade = pc.pattern == PATTERN_VEINED ? variation * (1.0 - wear) : variation;
    surface.color = mix(pc.baseColor.rgb * object.colorFactor.rgb + object.constColor.rgb, pc.wearColor.rgb, wear)
        * (1.0 + shade);
    surface.metallic = mix(pc.metallic, pc.wearMetallic, wear);
    // the faded relief still spreads the highlights, otherwise small surfaces would look polished
    const float roughness = mix(pc.roughness, pc.wearRoughness, wear) * (1.0 - 0.5 * shade);
    surface.roughness = filteredRoughness(surface.normal, sqrt(roughness * roughness + 0.5 * lost * lost * bump * bump));
    return surface;
}

#endif
