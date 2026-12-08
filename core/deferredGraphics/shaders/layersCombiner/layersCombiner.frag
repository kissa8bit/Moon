#version 450

#include "../../../workflows/shaders/__methods__/defines.glsl"
#include "../../../workflows/shaders/__methods__/geometricFunctions.glsl"
#include "../../../workflows/shaders/__methods__/colorFunctions.glsl"

layout(constant_id = 0) const int layersCount = 1;

layout(set = 0, binding = 0) uniform GlobalUniformBuffer {
    mat4 view;
    mat4 proj;
    mat4 invViewProj;
    vec2 viewport;
} global;

layout(set = 1, binding = 0) uniform sampler2D colorMap[layersCount];
layout(set = 1, binding = 1) uniform sampler2D bloomMap[layersCount];
layout(set = 1, binding = 2) uniform sampler2D depthMap[layersCount];   // only the first is read
layout(set = 1, binding = 3) uniform sampler2D skyboxMap;
layout(set = 1, binding = 4) uniform sampler2D skyboxBloomMap;
layout(set = 1, binding = 5) uniform sampler2D scatteringMap;
layout(set = 1, binding = 6) uniform sampler2D sslrMap;
layout(set = 1, binding = 7) uniform sampler2D ssaoMap;
layout(set = 1, binding = 8) uniform sampler2D symbolsMap;
layout(set = 1, binding = 9) uniform sampler2D symbolsBloomMap;
layout(set = 1, binding = 10) uniform sampler2D glowMap;
layout(set = 1, binding = 11) uniform sampler2D glowBloomMap;

layout(push_constant) uniform PC {
    float bloomThreshold;
} pc;

layout(location = 0) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outBloom;
layout(location = 2) out vec4 outBlur;

void main() {
    // Layers back to front, each over the ones behind it. Written out, not as a function taking
    // the sampler array: Adreno 830 refused to link the shader that did (arrays sized by a
    // specialization constant).
    outColor = vec4(0.0);
    outBloom = vec4(0.0);
    for (int i = layersCount - 1; i >= 0; --i) {
        const vec4 color = texture(colorMap[i], fragTexCoord);
        const vec4 bloom = texture(bloomMap[i], fragTexCoord);
        outColor = vec4(color.rgb * color.a + outColor.rgb * (1.0 - color.a), color.a + outColor.a * (1.0 - color.a));
        outBloom = vec4(bloom.rgb * bloom.a + outBloom.rgb * (1.0 - bloom.a), bloom.a + outBloom.a * (1.0 - bloom.a));
    }

    const float ao = texture(ssaoMap, fragTexCoord).r;
    outColor *= ao;

    if(texture(depthMap[0], fragTexCoord).r == 1.0) {
        outColor += texture(skyboxMap, fragTexCoord);
        outBloom += texture(skyboxBloomMap, fragTexCoord);
    }
    outColor += vec4(texture(sslrMap, fragTexCoord.xy).xyz, 0.0);

    // premultiplied, over the frame: the symbols, the glows over them
    const vec4 symbols = texture(symbolsMap, fragTexCoord);
    const vec4 symbolsBloom = texture(symbolsBloomMap, fragTexCoord);
    outColor = symbols + outColor * (1.0 - symbols.a);
    outBloom = symbolsBloom + outBloom * (1.0 - symbolsBloom.a);
    const vec4 glow = texture(glowMap, fragTexCoord);
    const vec4 glowBloom = texture(glowBloomMap, fragTexCoord);
    outColor = glow + outColor * (1.0 - glow.a);
    outBloom = glowBloom + outBloom * (1.0 - glowBloom.a);
    if(checkBrightness(outColor, pc.bloomThreshold)){
        outBloom += outColor;
    }

    outColor += vec4(texture(scatteringMap, fragTexCoord.xy).xyz, 0.0);
    outBlur = outColor;
}
