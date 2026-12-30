#include "baseCamera.h"

namespace moon::implementations {

void BaseCamera::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniform.create(device, utils::DescriptorPoolType::Cameras, interfaces::Camera::bindings(), imageCount);
}

void BaseCamera::setTransformation(const math::mat4& transformation) {
    setMatrices(transpose(inverse(transformation)), buffer().proj);
}

void BaseCamera::setProjection(const math::mat4& projection) {
    setMatrices(buffer().view, transpose(projection));
}

void BaseCamera::setMatrices(const math::mat4& view, const math::mat4& proj) {
    auto& data = change();
    data.invViewProj = math::inverse(view * proj);
    data.view = view;
    data.proj = proj;
    frustum = math::Frustum::fromViewProj(view * proj);
}

void BaseCamera::setViewport(float width, float height) {
    change().viewport = math::vec2{width, height};
}

bool BaseCamera::isVisible(const math::box& worldBox) const {
    return frustum.isVisible(worldBox);
}

}