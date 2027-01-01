#version 450

// Two triangles over the whole picture, see interfaces::fullscreenShader.

layout(location = 0) out vec2 fragTexCoord;

void main() {
    const vec2 corners[6] = vec2[](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
        vec2(1.0, 1.0), vec2(0.0, 1.0), vec2(0.0, 0.0));
    fragTexCoord = corners[gl_VertexIndex];
    gl_Position = vec4(2.0 * fragTexCoord - 1.0, 0.0, 1.0);
}
