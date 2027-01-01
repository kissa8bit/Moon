#ifndef SCENE_GLSL
#define SCENE_GLSL

// The set 0 of every pass but that of the shadows, see interfaces::SceneSets.

#include "shaders/methods/medium.glsl"

// must match implementations::CameraData
layout(set = 0, binding = 0) uniform Global {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 0, binding = 1) uniform Air {
    Medium medium;
};

#endif
