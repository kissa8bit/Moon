#include "spotLight.h"

namespace moon::implementations {

interfaces::LightType toLightType(SpotLight::Type type)
{
    moon::interfaces::LightType res{};
    switch (type)
    {
    case SpotLight::Type::circle:
        res = moon::interfaces::LightType::spotCircle;
        break;
    case SpotLight::Type::square:
        res = moon::interfaces::LightType::spotSquare;
        break;
    default:
        CHECK_M(false, "unknown SpotLight::Type");
        break;
    }
    return res;
}

SpotLight::SpotLight(Type type)
    : TexturedLight(interfaces::LightMask(toLightType(type)))
{}

void SpotLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    commandBuffer.draw(18);
}

void SpotLight::setTransformation(const math::mat4& transformation) {
    change().view = transpose(inverse(transformation));
}

math::box SpotLight::worldBoundingBox() const {
    // the buffer keeps the matrices transposed
    const auto fromLight = transpose(inverse(buffer().view * buffer().proj));
    math::box result;
    for (float x : { -1.0f, 1.0f })
    for (float y : { -1.0f, 1.0f })
    for (float z : { 0.0f, 1.0f }) {
        const math::vec4 corner = fromLight * math::vec4(x, y, z, 1.0f);
        const math::vec4 point(corner[0] / corner[3], corner[1] / corner[3], corner[2] / corner[3], 1.0f);
        result.min = math::min(result.min, point);
        result.max = math::max(result.max, point);
    }
    return result;
}

bool SpotLight::isVisible(const math::box& worldBox) const {
    return math::Frustum::fromViewProj(buffer().view * buffer().proj).isVisible(worldBox);
}

} // moon::implementations
