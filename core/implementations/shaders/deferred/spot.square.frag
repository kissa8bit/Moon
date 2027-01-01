#version 450

#include "shaders/interfaces/gbufferInput.glsl"
#include "shaders/interfaces/lightOutput.glsl"
#include "spot.glsl"

layout(set = 2, binding = 1) uniform sampler2D lightTexture;
layout(set = 2, binding = 2) uniform sampler2D shadowMap;

void main() {
    const Pixel pixel = readPixel();

    vec4 surface = pixel.color;
    if (!pixel.outlining) {
        surface = calcLight(pixel, shadowMap, lightTexture, SPOT_LIGHTING_TYPE_SQUARE);
        surface.rgb *= throughMedium(medium, pixel);
    }
    writeLight(surface, calcLightAir(medium, pixel.eye, pixel.ray, pixel.way, shadowMap, lightTexture, SPOT_LIGHTING_TYPE_SQUARE));
}
