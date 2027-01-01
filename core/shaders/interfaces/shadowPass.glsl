#ifndef SHADOW_PASS_GLSL
#define SHADOW_PASS_GLSL

// What the pass of the shadows gives its vertex shaders. There is no set of the scene: the set 0 is of the light, and that of
// the object comes next. To be included before the others.
#define OBJECT_SET 1

// the data of every light with shadows begin with these
layout(set = 0, binding = 0) uniform Light {
    mat4 proj;
    mat4 view;
} light;

#endif
