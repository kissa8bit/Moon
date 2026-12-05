#ifndef BASE_NOISE
#define BASE_NOISE

// Lattice hashing and 3D value noise with analytic derivatives.

uint latticeHash(const in ivec3 cell) {
    const uvec3 q = uvec3(cell);
    uint n = q.x * 1597334673u ^ q.y * 3812015801u ^ q.z * 2798796415u;
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = (n ^ (n >> 13u)) * 3266489917u;
    return n ^ (n >> 16u);
}

// a value in [-1, 1) for every cell
float latticeValue(const in ivec3 cell) {
    return float(latticeHash(cell) >> 8u) * (2.0 / 16777216.0) - 1.0;
}

// x - value in [-1, 1], yzw - its gradient
vec4 noise(const in vec3 position) {
    const ivec3 i = ivec3(floor(position));
    const vec3 f = fract(position);
    const vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    const vec3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    const float a = latticeValue(i + ivec3(0, 0, 0));
    const float b = latticeValue(i + ivec3(1, 0, 0));
    const float c = latticeValue(i + ivec3(0, 1, 0));
    const float d = latticeValue(i + ivec3(1, 1, 0));
    const float e = latticeValue(i + ivec3(0, 0, 1));
    const float g = latticeValue(i + ivec3(1, 0, 1));
    const float h = latticeValue(i + ivec3(0, 1, 1));
    const float k = latticeValue(i + ivec3(1, 1, 1));

    const float k1 = b - a;
    const float k2 = c - a;
    const float k3 = e - a;
    const float k4 = a - b - c + d;
    const float k5 = a - c - e + h;
    const float k6 = a - b - e + g;
    const float k7 = -a + b + c - d + e - g - h + k;

    const float value = a + k1 * u.x + k2 * u.y + k3 * u.z
        + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    const vec3 gradient = du * vec3(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);

    return vec4(value, gradient);
}

#endif
