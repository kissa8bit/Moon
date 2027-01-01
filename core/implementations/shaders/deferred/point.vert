#version 450

#include "shaders/methods/constants.glsl"
#include "shaders/methods/geometry.glsl"

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 2, binding = 0) uniform LightBufferObject {
    vec4 position;
    vec4 color;
    vec4 prop;  // x=radius, y=powerFactor, z=dropFactor, w=unused
} light;

layout(location = 0) out vec4 eyePosition;

#define SPHERE_LON 8
#define SPHERE_LAT 8
#define SPHERE_VERTEX_COUNT (SPHERE_LON * SPHERE_LAT * 6)

vec3 getSphereVertex(vec3 center, float radius, int index) {
    int vi = index % 6;
    int qi = index / 6;
    int i = qi % SPHERE_LON;
    int j = qi / SPHERE_LON;

    int di, dj;
    switch(vi) {
        case 0: di = 0; dj = 0; break;
        case 1: di = 1; dj = 0; break;
        case 2: di = 0; dj = 1; break;
        case 3: di = 1; dj = 0; break;
        case 4: di = 1; dj = 1; break;
        default: di = 0; dj = 1; break;
    }

    float theta = pi * float(j + dj) / float(SPHERE_LAT);
    float phi = 2.0 * pi * float(i + di) / float(SPHERE_LON);

    vec3 localPos = vec3(sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi));
    return center + radius * localPos;
}

void main() {
    eyePosition = vec4(viewPosition(global.view), 1.0f);

    const vec3 pos = getSphereVertex(light.position.xyz, light.prop.x, gl_VertexIndex);
    gl_Position = global.proj * global.view * vec4(pos, 1.0);
}
