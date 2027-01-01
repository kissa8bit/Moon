#version 450

#include "shaders/methods/geometry.glsl"

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 2, binding = 0) uniform LightBufferObject {
    mat4 proj;
    mat4 view;
    vec4 color;
    vec4 prop;
} light;

layout(location = 0) out vec4 eyePosition;

vec3 getPyramidVertex(const in mat4 proj, const in mat4 view, int index){
    vec3 u = getUDirection(view);
    vec3 v = getVDirection(view);
    vec3 n = getNDirection(view);
    float far = getFar(proj);
    float h = getH(proj, far);
    float w = getW(proj, far);
    vec3 position = viewPosition(view);
    vec3 center = position + far * n;
    vec3 x = w * u;
    vec3 y = h * v;

    switch(index){
        case 0:
            return position;
        case 1:
            return center + x + y;
        case 2:
            return center + x - y;
        case 3:
            return center - x - y;
        case 4:
            return center - x + y;
    }
    return vec3(0.0);
}

vec3 vertex[5];
int pyramid_indices[18] = int[](0,4,1,0,1,2,0,2,3,0,3,4,4,2,1,2,4,3);

void main() {
    eyePosition = vec4(viewPosition(global.view), 1.0f);

    const int index = pyramid_indices[gl_VertexIndex];
    const vec3 pos = getPyramidVertex(light.proj, light.view, index);
    gl_Position = global.proj * global.view * vec4(pos, 1.0);
}
