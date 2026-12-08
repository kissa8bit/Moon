#ifndef METHODS_OVERLAY_OUTPUT
#define METHODS_OVERLAY_OUTPUT

// The fragment stage of the workflows laid over the frame (workflows::OverlayGraphics). It writes what the frame shows and what the bloom
// spreads, both premultiplied: the alpha is how much of the frame under the fragment it covers.

#include "overlay.glsl"

layout(set = 1, binding = 0) uniform sampler2D sceneDepth;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outBloom;

// the scene drawn before is closer to the camera than the fragment
bool hiddenByScene() {
    return gl_FragCoord.z > texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
}

#endif
