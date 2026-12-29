#ifndef LIGHT_OUTPUT_GLSL
#define LIGHT_OUTPUT_GLSL

// What the passes of the light write, the surface and the air before it. What is laid over the surfaces later, as the
// ambient occlusion is, must not touch the air: then the air has an image of its own, see GraphicsParameters::separateAir.
layout(location = 0) out vec4 outColor;
layout(location = 2) out vec4 outAir;   // there is no such attachment if it is not separate

layout(constant_id = 1) const bool separateAir = false;

void writeLight(const in vec4 surface, const in vec3 air) {
    outColor = separateAir ? surface : vec4(surface.rgb + air, surface.a);
    if (separateAir) outAir = vec4(air, 0.0);
}

#endif
