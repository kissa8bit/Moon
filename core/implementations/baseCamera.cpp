#include "baseCamera.h"

#include <utils/operations.h>

namespace moon::implementations {

void BaseCamera::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

void BaseCamera::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniform.create(device, utils::DescriptorPoolType::Cameras, interfaces::Camera::bindings(), imageCount);
}

const BaseCamera::Buffer& BaseCamera::buffer() const {
    return uniform.data();
}

void BaseCamera::setTransformation(const math::mat4& transformation) {
    setMatrices(transpose(inverse(transformation)), uniform.data().proj);
}

void BaseCamera::setProjection(const math::mat4& projection) {
    setMatrices(uniform.data().view, transpose(projection));
}

void BaseCamera::setMatrices(const math::mat4& view, const math::mat4& proj) {
    auto& data = uniform.change();
    data.invViewProj = math::inverse(view * proj);
    data.view = view;
    data.proj = proj;
}

void BaseCamera::setViewport(float width, float height) {
    uniform.change().viewport = math::vec2{width, height};
}

math::Frustum BaseCamera::frustum() const {
    return math::Frustum::fromViewProj(uniform.data().view * uniform.data().proj);
}

math::mat4 BaseCamera::viewProj() const {
    return uniform.data().view * uniform.data().proj;
}

}