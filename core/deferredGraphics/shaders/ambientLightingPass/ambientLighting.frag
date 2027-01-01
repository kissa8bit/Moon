#version 450

#include "shaders/methods/packing.glsl"
#include "shaders/interfaces/gbufferInput.glsl"
#include "shaders/interfaces/lightOutput.glsl"

layout(push_constant) uniform PC {
    float minAmbientFactor;
} pc;

layout(location = 1) out vec4 outBloom;

void main() {
    const Pixel pixel = readPixel();
    const float ao = pc.minAmbientFactor * decodeParameter(0x00ff0000, 16, pixel.params) / 255.0f;
    const float through = throughMedium(medium, pixel);

    // the ambient light comes white from all sides, the air scatters as much of it as it takes
    const vec3 air = pc.minAmbientFactor * medium.color.rgb * (1.0 - through);
    // where nothing is drawn the air alone is seen
    const bool airAlone = pixel.depth == 1.0 && through < 1.0;

    writeLight(vec4(through * ao * pixel.color.rgb, airAlone ? 1.0 : pixel.color.a), air);
    // what is emitted is there already, it is multiplied by this
    outBloom = vec4(vec3(through), 1.0);
}
