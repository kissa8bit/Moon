#include "pointLight.h"

namespace moon::implementations {

static constexpr uint32_t kSphereVertexCount = 8 * 8 * 6;

PointLight::PointLight()
    : Light(interfaces::LightMask(interfaces::LightType::pointLight))
{}

void PointLight::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = utils::Texture::createEmpty(device, commandBuffer);
    });
    texture.destroyCache();

    uniform.create(device, utils::DescriptorPoolType::Lights, interfaces::Light::bindings(), imageCount, { texture });
}

void PointLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    commandBuffer.draw(kSphereVertexCount);
}

void PointLight::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

PointLight::Buffer& PointLight::change() {
    return uniform.change();
}

const PointLight::Buffer& PointLight::buffer() const {
    return uniform.data();
}

void PointLight::setTransformation(const math::mat4& transformation) {
    change().position = transformation * math::vec4(0.0f, 0.0f, 0.0f, 1.0f);
}

} // moon::implementations
