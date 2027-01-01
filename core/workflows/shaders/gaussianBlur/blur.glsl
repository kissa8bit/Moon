// The blur of what is out of focus along one side of the picture. DIRECTION, that side, is to be defined before.

layout(set = 0, binding = 0) uniform sampler2D color;
layout(set = 0, binding = 1) uniform sampler2D depth;

layout(location = 0) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

layout(push_constant) uniform PC {
    float depth;
} pc;

float factorial(uint n){
    float result = 1;
    for(uint i = 1; i <= n; i++){
        result *= float(i);
    }
    return result;
}

float C(uint n, uint m){
    if (m > n) return 0.0;
    return factorial(n) / factorial(n - m) / factorial(m);
}

float power(float m, uint n){
    float result = 1;
    for(uint i = 1; i <= n; i++){
        result *= m;
    }
    return result;
}

vec4 blur(sampler2D tex, sampler2D depth, const in vec2 texCoord, const in vec2 dir, const in float userDepthCutoff) {
    const bool isUserSetDepth = userDepthCutoff > 0.0;

    const float focusDepth = isUserSetDepth ? userDepthCutoff : texture(depth, vec2(0.5, 0.5)).r;
    const float pixelDepth = texture(depth, texCoord).r;
    const float diff = abs(pixelDepth - focusDepth);

    if(isUserSetDepth){
        if (pixelDepth < focusDepth) {
            return texture(tex, texCoord);
        }
    } else{
        const float focusRange = 0.05;
        if (diff < focusRange) {
            return texture(tex, texCoord);
        }
    }
    
    const uint N = min(uint(100.0f * clamp(diff, 0.0f, 1.0f)), 16u);
    const uint n = 2 * N;
    const float sum = power(2, n);

    const vec2 texOffset = 1.0 / textureSize(tex, 0);
    vec3 result = texture(tex, texCoord).rgb * C(n, N) / sum;

    for(int i = 1; i < int(N) + 1; ++i) {
        float x = texOffset.x * i;
        float y = texOffset.y * i;
        float weight = C(n, N - uint(i)) / sum;
        result += texture(tex, texCoord + dir * vec2(x, y)).rgb * weight;
        result += texture(tex, texCoord - dir * vec2(x, y)).rgb * weight;
    }

    return vec4(result, 1.0);
}

void main() {
    // The y-pass reads what the x-pass has written. The pixels in focus must NOT be written as vec4(0.0): the kernel takes the
    // neighbours too, and zeros would get into the blurred colour of the pixels out of focus nearby, producing large
    // tile-sized patches of incorrectly dark color that flicker randomly each frame. blur() gives the colour as it is for them.
    outColor = blur(color, depth, fragTexCoord, DIRECTION, pc.depth);
}
