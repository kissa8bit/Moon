#version 450

#include "shaders/interfaces/gbufferInput.glsl"
#include "shaders/interfaces/lightOutput.glsl"
#include "point.glsl"

layout(constant_id = 0) const int scattering = SCATTERING_OFF;
const bool lightsAir = scattering != SCATTERING_OFF;

void main() {
    const Pixel pixel = readPixel();

    // Scene geometry is outside the point light radius
    if (!lightsAir && !pixel.outlining && length(pixel.position - light.position.xyz) > light.prop.x) {
        discard;
    }

    vec4 surface = pixel.color;
    if (!pixel.outlining) {
        surface = calcPointLight(pixel);
        surface.rgb *= throughMedium(medium, pixel);
    }
    writeLight(surface, lightsAir ? calcPointLightAir(medium, pixel.eye, pixel.ray, pixel.way) : vec3(0.0));
}
