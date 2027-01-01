#version 450

void main() {
    // Full-screen triangle. Depth = 1.0 so the hardware depth test (GREATER)
    // passes for all pixels that have scene geometry (depth < 1.0) and
    // discards sky pixels (cleared to depth = 1.0).
    const vec2 positions[3] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );
    gl_Position = vec4(positions[gl_VertexIndex], 1.0, 1.0);
}
