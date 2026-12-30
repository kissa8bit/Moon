#include "directionalLight.h"

#include <utils/operations.h>

namespace moon::implementations {

DirectionalLight::DirectionalLight()
    : TexturedLight(interfaces::LightMask(interfaces::LightType::directional))
{}

void DirectionalLight::setEnable(bool enable) { enabled = enable; }
bool DirectionalLight::isEnable() const { return enabled; }

void DirectionalLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (enabled) commandBuffer.draw(3);
}

void DirectionalLight::setTransformation(const math::mat4& transformation) {
    change().view = transpose(inverse(transformation));
}

} // moon::implementations
