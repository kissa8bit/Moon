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
    : Light(interfaces::LightMask(toLightType(type)))
{}

void SpotLight::setTexture(const std::filesystem::path& path) {
    texturePath = path;
}

void SpotLight::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = texturePath.empty() ? utils::Texture::createEmpty(device, commandBuffer) : utils::Texture(texturePath, device, device.device(), commandBuffer);
    });
    texture.destroyCache();

    uniform.create(device, utils::DescriptorPoolType::Lights, interfaces::Light::bindings(), imageCount, { texture });
}

void SpotLight::render(const utils::FrameCommandBuffer& commandBuffer) const {
    commandBuffer.draw(18);
}

void SpotLight::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

SpotLight::Buffer& SpotLight::change() {
    return uniform.change();
}

const SpotLight::Buffer& SpotLight::buffer() const {
    return uniform.data();
}

void SpotLight::setTransformation(const math::mat4& transformation) {
    change().view = transpose(inverse(transformation));
}

std::optional<math::Frustum> SpotLight::frustum() const {
    return math::Frustum::fromViewProj(uniform.data().view * uniform.data().proj);
}

bool SpotLight::isVisibleFrom(const math::Frustum& cameraFrustum) const {
    const auto vp_cpp = uniform.data().view * uniform.data().proj;
    const auto inv_vp = transpose(inverse(vp_cpp));

    const math::vec4 ndcCorners[8] = {
        {-1, -1, 0, 1}, { 1, -1, 0, 1}, {-1,  1, 0, 1}, { 1,  1, 0, 1},
        {-1, -1, 1, 1}, { 1, -1, 1, 1}, {-1,  1, 1, 1}, { 1,  1, 1, 1}
    };

    math::vec4 worldCorners[8];
    for (int i = 0; i < 8; i++) {
        const auto wh = inv_vp * ndcCorners[i];
        const float w = wh[3];
        worldCorners[i] = { wh[0] / w, wh[1] / w, wh[2] / w, 1.0f };
    }

    for (const auto& plane : cameraFrustum.planes) {
        bool allOutside = true;
        for (const auto& corner : worldCorners) {
            if (plane[0] * corner[0] + plane[1] * corner[1] + plane[2] * corner[2] + plane[3] >= 0.0f) {
                allOutside = false;
                break;
            }
        }
        if (allOutside) return false;
    }
    return true;
}

} // moon::implementations
