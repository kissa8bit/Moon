#version 450
#extension GL_GOOGLE_include_directive : require

#include "../__methods__/overlayOutput.glsl"

layout(location = 0) in vec2 inLocal;
layout(location = 1) flat in vec4 inGlow;

// Pure light, added to what is there and hiding nothing (the alpha stays 0). The light is split: the share
// in its alpha is shown in the frame as it is, the rest is spread by the bloom.
void main()
{
    if (hiddenByScene()) discard;

    const float d2 = dot(inLocal, inLocal);
    if (d2 >= 1.0) discard;
    // no edge and no bright core: the light thins out smoothly from the middle
    const float falloff = 1.0 - d2;
    const vec3 glow = falloff * falloff * falloff * inGlow.rgb;

    outColor = vec4(glow * inGlow.a, 0.0);
    outBloom = vec4(glow * (1.0 - inGlow.a), 0.0);
}
