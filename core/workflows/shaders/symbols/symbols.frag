#version 450
#extension GL_GOOGLE_include_directive : require

#include "../__methods__/overlayOutput.glsl"
#include "symbols.glsl"

layout(location = 0) in vec2 inLocal;

// The strokes are the upper halves of tubes, they are not lit by the lights of the scene but by one of their
// own, from the upper left and towards the viewer in the plane of the line. The object gives the colour
// and the gloss of the highlight on them.
const vec3 LIGHT = vec3(-0.6, 0.6, 0.5);
const float SHADOW = 0.45;      // the share of the colour left on the far side
const float LIGHT_POWER = 4.0;  // of the highlight
const float TIMES_SIZE = 0.8;   // of the half width of a symbol

// the codes of the symbols, as implementations::SymbolsObject::Code: 0 - 9 are the digits
const uint TIMES = 10u;
const uint MINUS = 11u;
// a space and the unknown codes have no strokes

// the segments of the symbols drawn with them: bits from the lowest - top, upper right, lower right, bottom,
// lower left, upper left, middle
const uint SEGMENTS[12] = uint[](0x3Fu, 0x06u, 0x5Bu, 0x4Fu, 0x66u, 0x6Du, 0x7Du, 0x07u, 0x7Fu, 0x6Fu, 0x00u, 0x40u);

uint segmentsOf(const in uint code) {
    return code <= MINUS ? SEGMENTS[code] : 0u;
}

// from the closest point of the segment to the given one
vec2 awayFromSegment(const in vec2 point, const in vec2 from, const in vec2 to) {
    const vec2 along = to - from;
    return point - from - along * clamp(dot(point - from, along) / dot(along, along), 0.0, 1.0);
}

// from the closest segment of the symbol to the point, the symbol is centred at zero;
// far away if it has no segments
vec2 awayFromSegments(vec2 point, const in uint code, const in vec2 half_) {
    const vec2 ends[14] = vec2[](
        vec2(-1.0, 1.0), vec2(1.0, 1.0),
        vec2(1.0, 1.0), vec2(1.0, 0.0),
        vec2(1.0, 0.0), vec2(1.0, -1.0),
        vec2(-1.0, -1.0), vec2(1.0, -1.0),
        vec2(-1.0, 0.0), vec2(-1.0, -1.0),
        vec2(-1.0, 1.0), vec2(-1.0, 0.0),
        vec2(-1.0, 0.0), vec2(1.0, 0.0));

    // the one is a single stroke on the right side, it is moved to the middle of its place
    if (code == 1u) {
        point.x += half_.x;
    }

    const uint segments = segmentsOf(code);
    vec2 closest = vec2(1e5);
    for (int i = 0; i < 7; i++) {
        if ((segments & (1u << i)) == 0u) continue;
        const vec2 away = awayFromSegment(point, ends[2 * i] * half_, ends[2 * i + 1] * half_);
        if (dot(away, away) < dot(closest, closest)) {
            closest = away;
        }
    }
    return closest;
}

// The bloom colour of the object is the glow of the strokes, strongest along their middles: the object
// tells which share of it is painted on them and which is emitted.
void main()
{
    if (hiddenByScene()) discard;

    const float height = symbols.height;
    const float stroke = symbols.stroke;
    const int count = int(symbols.count);
    const float advance = height * (SYMBOL_WIDTH + SYMBOL_GAP);
    const float left = -0.5 * lineWidth();

    // the place of the symbol under the fragment, counted from the left
    const int place = clamp(int(floor((inLocal.x - left + 0.5 * height * SYMBOL_GAP) / advance)), 0, count - 1);
    const uint code = symbolCode(place);

    const vec2 centre = vec2(left + 0.5 * height * SYMBOL_WIDTH + float(place) * advance, 0.0);
    const vec2 half_ = 0.5 * height * vec2(SYMBOL_WIDTH, 1.0) - stroke;
    vec2 across;
    if (code == TIMES) {
        // two crossed strokes, lower than the digits
        const vec2 point = inLocal - centre;
        const vec2 corner = vec2(half_.x) * TIMES_SIZE;
        const vec2 one = awayFromSegment(point, -corner, corner);
        const vec2 other = awayFromSegment(point, vec2(-corner.x, corner.y), vec2(corner.x, -corner.y));
        across = (dot(one, one) < dot(other, other) ? one : other) / stroke;
    } else {
        across = awayFromSegments(inLocal - centre, code, half_) / stroke;
    }
    const float side = dot(across, across);
    if (side > 1.0) discard;

    const vec2 tilt = across * 0.9;
    const vec3 normal = vec3(tilt, sqrt(max(1.0 - dot(tilt, tilt), 0.04)));
    const vec3 light = normalize(LIGHT);
    const float shade = mix(SHADOW, 1.0, max(dot(normal, light), 0.0));
    // Blinn-Phong with the exponent of the roughness, the viewer looks along the normal of the line
    const float alpha = max(symbols.roughness * symbols.roughness, 0.05);
    const float exponent = 2.0 / (alpha * alpha) - 2.0;
    const float highlight = (exponent + 8.0) / 25.13 * pow(max(dot(normal, normalize(light + vec3(0.0, 0.0, 1.0))), 0.0), exponent);

    const float glow = 1.0 - 0.6 * side;
    const vec3 color = mix(symbols.color.rgb, symbols.bloom.rgb, glow * symbols.glowPaint);
    const vec3 reflectance = mix(vec3(0.04), color, symbols.metallic);
    outColor = vec4(shade * (1.0 - symbols.metallic) * color + LIGHT_POWER * highlight * reflectance, 1.0);
    outBloom = vec4(glow * (1.0 - symbols.glowPaint) * symbols.bloom.rgb, 1.0);
}
