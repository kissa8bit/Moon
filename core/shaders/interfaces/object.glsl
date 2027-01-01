#ifndef OBJECT_GLSL
#define OBJECT_GLSL

// The set of an object, see implementations::BaseObject. In the pass of the shadows it has another number, see shadowPass.glsl.
#ifndef OBJECT_SET
#define OBJECT_SET 2
#endif

struct Outlining {
    vec4 color;
    float width;
};

// must match implementations::BaseObjectData
layout(set = OBJECT_SET, binding = 0) uniform Object {
    mat4 matrix;
    vec4 constColor;
    vec4 colorFactor;
    vec4 bloomColor;
    vec4 bloomFactor;
    Outlining outlining;
} object;

#endif
