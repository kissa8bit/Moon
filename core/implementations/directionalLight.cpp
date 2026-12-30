#include "directionalLight.h"

#include <utils/operations.h>

namespace moon::implementations {

DirectionalLight::DirectionalLight()
    : Light(interfaces::LightMask(interfaces::LightType::directional))
{}

void DirectionalLight::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = utils::Texture::createEmpty(device, commandBuffer);
    });
    texture.destroyCache();

    uniform.create(device, utils::DescriptorPoolType::Lights, interfaces::Light::bindings(), imageCount, { texture });
}

void DirectionalLight::setEnable(bool enable) { enabled = enable; }
bool DirectionalLight::isEnable() const { return enabled; }

void DirectionalLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    if (enabled) commandBuffer.draw(3);
}

void DirectionalLight::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

DirectionalLight::Buffer& DirectionalLight::change() {
    return uniform.change();
}

const DirectionalLight::Buffer& DirectionalLight::buffer() const {
    return uniform.data();
}

void DirectionalLight::setTransformation(const math::mat4& transformation) {
    change().view = transpose(inverse(transformation));
}

} // moon::implementations
