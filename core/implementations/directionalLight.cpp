#include "directionalLight.h"

#include "lightShaders.h"

namespace moon::implementations {

const interfaces::LightShaders& DirectionalLight::shaders() const {
    static const auto shaders = lightShaders("directional", "directional", { interfaces::Scattering::off, interfaces::Scattering::simple });
    return shaders;
}

void DirectionalLight::setEnable(bool enable) { enabled = enable; }
bool DirectionalLight::isEnable() const { return enabled; }

void DirectionalLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (enabled) commandBuffer.draw(3);
}

void DirectionalLight::setTransformation(const math::mat4& transformation) {
    change().view = transpose(inverse(transformation));
}

} // moon::implementations
