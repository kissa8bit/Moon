#version 450

layout(constant_id = 0) const int layersCount = 1;

layout(set = 0, binding = 0) uniform sampler2D colorMap[layersCount];
layout(set = 0, binding = 1) uniform sampler2D bloomMap[layersCount];
layout(set = 0, binding = 2) uniform sampler2D depthMap[layersCount];   // only the first is read
layout(set = 0, binding = 3) uniform sampler2D skyboxMap;
layout(set = 0, binding = 4) uniform sampler2D skyboxBloomMap;
layout(set = 0, binding = 5) uniform sampler2D scatteringMap;
layout(set = 0, binding = 6) uniform sampler2D sslrMap;
layout(set = 0, binding = 7) uniform sampler2D ssaoMap;
layout(set = 0, binding = 8) uniform sampler2D overlayMap;
layout(set = 0, binding = 9) uniform sampler2D overlayBloomMap;

layout(push_constant) uniform PC {
    float bloomThreshold;
} pc;

layout(location = 0) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outBloom;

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
    outColor += vec4(texture(scatteringMap, fragTexCoord.xy).xyz, 0.0);

    // premultiplied, over the frame
    const vec4 overlay = texture(overlayMap, fragTexCoord);
    const vec4 overlayBloom = texture(overlayBloomMap, fragTexCoord);
    outColor = overlay + outColor * (1.0 - overlay.a);
    outBloom = overlayBloom + outBloom * (1.0 - overlayBloom.a);

    // The light over the threshold goes into the bloom, out of the colour: none is counted twice, and at the threshold
    // there is no step, which would draw an edge round what is lit brightly.
    const float brightness = dot(outColor.rgb, vec3(0.2126, 0.7152, 0.0722));
    const vec3 excess = outColor.rgb * (max(brightness - pc.bloomThreshold, 0.0) / max(brightness, 1e-4));
    outBloom.rgb += excess;
    outColor.rgb -= excess;
}
