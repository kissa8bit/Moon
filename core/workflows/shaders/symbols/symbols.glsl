#ifndef WORKFLOWS_SYMBOLS
#define WORKFLOWS_SYMBOLS

// The line of symbols, shared by both stages. See implementations::SymbolsObject.

#include "../__methods__/overlay.glsl"

// sizes of a symbol and of the space between the symbols, in heights of a symbol,
// the same as in implementations::SymbolsObject
#define SYMBOL_WIDTH 0.56
#define SYMBOL_GAP 0.2

// must match implementations::SymbolsObject::Buffer
layout (set = 2, binding = 0) uniform SymbolsBuffer
{
    mat4 matrix;
    vec4 color;
    vec4 bloom;
    float height;
    float stroke;
    float metallic;
    float roughness;
    float glowPaint;
    uint count;
    uvec4 codes;
} symbols;

uint symbolCode(const in int place) {
    return (symbols.codes[place / 4] >> (8u * uint(place % 4))) & 0xFFu;
}

float lineWidth() {
    const float count = float(symbols.count);
    return symbols.height * (count * SYMBOL_WIDTH + max(count - 1.0, 0.0) * SYMBOL_GAP);
}

#endif
