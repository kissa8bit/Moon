#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"

layout(constant_id = 0) const int bloomCount = 1;

layout(set = 0, binding = 0) uniform sampler2D Sampler;
layout(set = 0, binding = 1) uniform sampler2D blurSampler;
layout(set = 0, binding = 2) uniform sampler2D bloomSampler;
layout(set = 0, binding = 3) uniform sampler2D bbSampler;

//vec4 colorBloomFactor[bloomCount] = vec4[](
//    vec4(1.0f,0.0f,0.0f,1.0f),
//    vec4(0.0f,0.0f,1.0f,1.0f),
//    vec4(0.0f,1.0f,0.0f,1.0f),
//    vec4(1.0f,0.0f,0.0f,1.0f),
//    vec4(0.0f,0.0f,1.0f,1.0f),
//    vec4(0.0f,1.0f,0.0f,1.0f),
//    vec4(1.0f,0.0f,0.0f,1.0f),
//    vec4(1.0f,1.0f,1.0f,1.0f)
//);

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

// must match deferredGraphics::ToneMapping
#define TONE_MAPPING_NONE 0u
#define TONE_MAPPING_ACES 1u
#define TONE_MAPPING_AGX 2u
#define TONE_MAPPING_AGX_PUNCHY 3u

layout(push_constant) uniform PC {
    vec2 offset;
    vec2 size;
    uint toneMapping;
    float exposure;
} pc;

vec3 acesFilm(const in vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// AgX: into its working space, log2 encoded over its range, through the sigmoid fitted by a polynomial; the look,
// then back and from the display encoding to linear: the swapchain encodes to sRGB itself.
vec3 agxContrast(const in vec3 x) {
    const vec3 x2 = x * x;
    const vec3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

vec3 agx(const in vec3 color, const in bool punchy) {
    const mat3 inset = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 outset = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float minEv = -12.47393, maxEv = 4.026069;

    vec3 x = inset * max(color, vec3(1e-10));
    x = (clamp(log2(x), minEv, maxEv) - minEv) / (maxEv - minEv);
    x = clamp(agxContrast(x), 0.0, 1.0);
    if (punchy) {
        const float luma = dot(x, vec3(0.2126, 0.7152, 0.0722));
        x = pow(x, vec3(1.35));
        x = max(luma + 1.4 * (x - luma), vec3(0.0));
    }
    return pow(max(outset * x, vec3(0.0)), vec3(2.2));
}

vec4 blur(sampler2D Sampler, vec2 TexCoord) {
    float twoPi = 2 * pi;

    float Directions = 16.0; // BLUR DIRECTIONS (Default 16.0 - More is better but slower)
    float Quality = 3.0; // BLUR QUALITY (Default 4.0 - More is better but slower)
    float Size = 8.0; // BLUR SIZE (Radius)

    vec2 Radius = Size / textureSize(blurSampler, 0);

    // Normalized pixel coordinates (from 0 to 1)
    vec2 uv = TexCoord;
    // Pixel colour
    vec4 Color = texture(Sampler, uv);

    // Blur calculations
    for(float d = 0.0; d < twoPi; d += twoPi / Directions) {
        for(float i = 1.0 / Quality; i <= 1.0; i += 1.0 / Quality) {
            Color += texture(Sampler, uv + vec2(cos(d), sin(d)) * Radius * i);
        }
    }

    // Output to screen
    return Color /= Quality * Directions - 15.0;
}

vec4 radialBlur(sampler2D Sampler, vec2 TexCoord) {
    int Samples = 128;
    float Intensity = 0.125, Decay = 0.96875;
    vec2 Direction = vec2(0.5) - TexCoord;
    Direction /= Samples;
    vec3 Color = texture(Sampler, TexCoord).xyz;

    for(int Sample = 0; Sample < Samples; Sample++) {
        Color += texture(Sampler, TexCoord).xyz * Intensity;
        Intensity *= Decay;
        TexCoord += Direction;
    }

    return vec4(Color, 1.0);
}

void main() {
    outColor = vec4(0.0, 0.0, 0.0, 1.0);

    const vec4 baseColor = texture(Sampler, fragTexCoord);
    const vec4 blurColor = texture(blurSampler, fragTexCoord);
    outColor += dot(blurColor.xyz, blurColor.xyz) > 0.0f ? blurColor : baseColor;
    outColor += texture(bloomSampler, fragTexCoord);
    if (pc.toneMapping == TONE_MAPPING_ACES) {
        outColor.rgb = acesFilm(pc.exposure * outColor.rgb);
    } else if (pc.toneMapping == TONE_MAPPING_AGX || pc.toneMapping == TONE_MAPPING_AGX_PUNCHY) {
        outColor.rgb = agx(pc.exposure * outColor.rgb, pc.toneMapping == TONE_MAPPING_AGX_PUNCHY);
    }
    outColor += texture(bbSampler,fragTexCoord); // overlays keep their colours
}
