#include "pointLight.h"

namespace moon::implementations {

static constexpr uint32_t kSphereVertexCount = 8 * 8 * 6;

PointLight::PointLight()
    : TexturedLight(interfaces::LightMask(interfaces::LightType::pointLight))
{}

void PointLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    commandBuffer.draw(kSphereVertexCount);
}

void PointLight::setTransformation(const math::mat4& transformation) {
    change().position = transformation * math::vec4(0.0f, 0.0f, 0.0f, 1.0f);
}

} // moon::implementations
