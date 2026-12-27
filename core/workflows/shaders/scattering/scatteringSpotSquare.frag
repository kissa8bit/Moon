#version 450

#include "scatteringBase.glsl"

layout(location = 0) out vec4 outScattering;

void main() {
    outScattering = vec4(lightScattering(SPOT_LIGHTING_TYPE_SQUARE), 0.0);
}
