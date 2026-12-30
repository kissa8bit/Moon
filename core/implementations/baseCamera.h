#ifndef MOON_IMPLEMENTATIONS_BASE_CAMERA_H
#define MOON_IMPLEMENTATIONS_BASE_CAMERA_H

#include <utils/uniformSet.h>

#include <math/linearAlgebra.h>

#include <interfaces/camera.h>

namespace moon::implementations {

class BaseCamera : public interfaces::Camera
{
public:
    struct Buffer {
        alignas(16) math::mat4 view{ 1.0f };
        alignas(16) math::mat4 proj{ 1.0f };
        alignas(16) math::mat4 invViewProj{ 1.0f };
        alignas(8)  math::vec2 viewport{ 0.0f };
    };

    const Buffer& buffer() const;

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;
    void setProjection(const math::mat4& projection);
    void setViewport(float width, float height) override;
    math::Frustum frustum() const override;
    math::mat4 viewProj() const override;

private:
    utils::UniformSet<Buffer> uniform;

    void setMatrices(const math::mat4& view, const math::mat4& proj);

    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_BASE_CAMERA_H