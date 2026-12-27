#ifndef GEOMETRIC_FUNCTIONS
#define GEOMETRIC_FUNCTIONS

#include "defines.glsl"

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

bool outsideSpot(const in mat4 proj, const in uint type, const in vec4 localPosition) {
    // Project x and y using the projection matrix elements, which encode both fov and aspect.
    // At the frustum boundary, |ex| and |ey| equal -localPosition.z (nz).
    const float nz = -localPosition.z;
    const float ex = localPosition.x * proj[0][0];
    const float ey = localPosition.y * proj[1][1];

    switch(type) {
        case SPOT_LIGHTING_TYPE_CIRCLE: {
            return sqrt(ex * ex + ey * ey) >= nz;
        }
        case SPOT_LIGHTING_TYPE_SQUARE: {
            return abs(ex) >= nz || abs(ey) >= nz;
        }
        default: {
            break;
        }
    }
    return true;
}

float zProj(const in mat4 projview, const in vec4 position){
    return projview[0][2] * position.x + projview[1][2] * position.y + projview[2][2] * position.z + projview[3][2] * position.w;
}

float wProj(const in mat4 projview, const in vec4 position){
    return projview[0][3] * position.x + projview[1][3] * position.y + projview[2][3] * position.z + projview[3][3] * position.w;
}

float depthProj(const in mat4 projview, vec4 position){
    return zProj(projview, position) / wProj(projview, position);
}

float linesIntersection(vec3 a, vec3 da, vec3 b, vec3 db){
    const float eps = 1e-5;
    const vec3 a_b = a - b;

    float detM = db.y*da.x - db.x*da.y;
    if(abs(detM) > eps){
        return -(db.y*a_b.x - db.x*a_b.y) / detM;
    }
    detM = db.z*da.x - db.x*da.z;
    if(abs(detM) > eps){
        return -(db.z*a_b.x - db.x*a_b.z) / detM;
    }
    detM = db.z*da.y - db.y*da.z;
    if(abs(detM) > eps){
        return -(db.z*a_b.y - db.y*a_b.z) / detM;
    }

    return 0.0f;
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

// The part of a ray inside a volume: from x to y along it, there is none if x is not less than y.
const vec2 NO_PART = vec2(0.0);

// around the origin
vec2 partInSphere(const in float radius, const in vec3 eye, const in vec3 ray) {
    const float middle = -dot(eye, ray);
    const float half2 = radius * radius - (dot(eye, eye) - middle * middle);
    return half2 > 0.0 ? middle + sqrt(half2) * vec2(-1.0, 1.0) : NO_PART;
}

// leaves where at + change * way > 0
vec2 cutPart(const in vec2 part, const in float at, const in float change) {
    if (change == 0.0) return at > 0.0 ? part : NO_PART;
    const float end = -at / change;
    return change > 0.0 ? vec2(max(part.x, end), part.y) : vec2(part.x, min(part.y, end));
}

// The same volume as outsideSpot has, up to the far plane; the eye and the ray in the view space of the light.
vec2 partInSpot(const in mat4 proj, const in uint type, const in vec3 eye, const in vec3 ray) {
    // z goes forward from the light, at the edge of the spot x and y are equal to it
    const vec3 scale = vec3(proj[0][0], proj[1][1], -1.0);
    const vec3 e = scale * eye;
    const vec3 r = scale * ray;

    vec2 part = vec2(-1e10, 1e10);
    part = cutPart(part, e.z, r.z);
    part = cutPart(part, getFar(proj) - e.z, -r.z);

    if (type == SPOT_LIGHTING_TYPE_SQUARE) {
        part = cutPart(part, e.z - e.x, r.z - r.x);
        part = cutPart(part, e.z + e.x, r.z + r.x);
        part = cutPart(part, e.z - e.y, r.z - r.y);
        return cutPart(part, e.z + e.y, r.z + r.y);
    }

    // z^2 - x^2 - y^2 = a t^2 + 2 b t + c > 0
    float a = r.z * r.z - dot(r.xy, r.xy);
    if (abs(a) < 1e-7) a = -1e-7;
    const float b = e.z * r.z - dot(e.xy, r.xy);
    const float c = e.z * e.z - dot(e.xy, e.xy);
    const float d = b * b - a * c;
    if (d <= 0.0) return NO_PART;
    const float q = -(b + (b < 0.0 ? -sqrt(d) : sqrt(d)));
    const vec2 roots = vec2(min(q / a, c / q), max(q / a, c / q));
    // across the cone it is between the roots, along the cone - beyond one of them, on the side it shines to
    if (a < 0.0) return vec2(max(part.x, roots.x), min(part.y, roots.y));
    return r.z > 0.0 ? vec2(max(part.x, roots.y), part.y) : vec2(part.x, min(part.y, roots.x));
}

#define PYRAMID_INDICES int pyramid_indices[18] = int[](0,4,1,0,1,2,0,2,3,0,3,4,4,2,1,2,4,3);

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

#endif