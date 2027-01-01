#ifndef PACKING_GLSL
#define PACKING_GLSL

// What the G-buffer keeps of a surface besides its normal and colour: in one float, a byte for each. The last byte is for
// an outline, which is not a surface.

float packSurface(const in float roughness, const in float metallic, const in float ao) {
    return uintBitsToFloat(uint(255.0 * roughness) | (uint(255.0 * metallic) << 8) | (uint(255.0 * ao) << 16));
}

float packOutline() {
    return uintBitsToFloat(1u << 24);
}

uint packedByte(const in float params, const in int number) {
    return bitfieldExtract(floatBitsToUint(params), 8 * number, 8);
}

float packedRoughness(const in float params) { return float(packedByte(params, 0)) / 255.0; }
float packedMetallic(const in float params) { return float(packedByte(params, 1)) / 255.0; }
float packedOcclusion(const in float params) { return float(packedByte(params, 2)) / 255.0; }
bool isOutline(const in float params) { return packedByte(params, 3) == 1; }

#endif
