#ifndef LIGHT_DROP_GLSL
#define LIGHT_DROP_GLSL

float lightDrop(const float distance) {
    return pow(distance, 2);
}

#endif
