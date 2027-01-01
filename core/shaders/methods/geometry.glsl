#ifndef GEOMETRY_GLSL
#define GEOMETRY_GLSL

bool checkZeroNormal(const in vec3 normal) {
    return normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0;
}

float getAspect(const in mat4 proj){
    return - proj[1][1] / proj[0][0];
}

float getFov(const in mat4 proj){
    return 2.0 * atan(- 1.0 / proj[1][1]);
}

float getFar(const in mat4 proj){
    return proj[3][2] / (proj[2][2] + 1.0);
}

float getH(const in mat4 proj, float far){
    return - far / proj[1][1];
}

float getW(const in mat4 proj, float far){
    return - far / proj[0][0];
}

vec3 getUDirection(const in mat4 view){
    return normalize(vec3(view[0][0], view[1][0], view[2][0]));
}

vec3 getVDirection(const in mat4 view){
    return normalize(vec3(view[0][1], view[1][1], view[2][1]));
}

vec3 getNDirection(const in mat4 view){
    return - normalize(vec3(view[0][2], view[1][2], view[2][2]));
}

bool isInside(const in vec2 coords) {
    return coords.x > 0.0 && coords.y > 0.0 && coords.x < 1.0 && coords.y < 1.0;
}

vec4 positionProj(const in mat4 projview, const in vec4 position) {
    const vec4 positionProj = projview * position;
    return positionProj / positionProj.w;
}

vec3 normalizedCoords(const in mat4 projMatrix, const in vec4 position){
    const vec4 projection = projMatrix * position;
    return vec3(projection.xy / projection.w * 0.5f + 0.5f, projection.z / projection.w);
}

vec3 viewPosition(const in mat4 view) {
    return -transpose(mat3(view)) * vec3(view[3]);
}

vec2 encodeSphericalNormal(vec3 n) {
    return vec2(atan(n.y, n.x), acos(clamp(n.z, -1.0, 1.0)));
}

vec3 decodeSphericalNormal(vec2 s) {
    float sinTheta = sin(s.y);
    return vec3(sinTheta * cos(s.x), sinTheta * sin(s.x), cos(s.y));
}

vec3 reconstructPosition(mat4 invViewProj, vec2 screenUV, float depth) {
    vec2 ndc = screenUV * 2.0 - 1.0;
    vec4 clip = vec4(ndc, depth, 1.0);
    vec4 world = invViewProj * clip;
    return world.xyz / world.w;
}

// The direction from the eye through the point of the screen, a unit vector. Not through reconstructPosition: the far end of
// the view may be infinitely far.
vec3 viewRay(mat4 invViewProj, vec2 screenUV, vec3 eye) {
    const vec4 far = invViewProj * vec4(screenUV * 2.0 - 1.0, 1.0, 1.0);
    return normalize(far.xyz - far.w * eye);
}

#endif
