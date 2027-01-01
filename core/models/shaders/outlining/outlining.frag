#version 450

#include "shaders/interfaces/gbufferOutput.glsl"

layout(location = 0) in vec4 color;

void main() {
    writeOutline(color);
}
