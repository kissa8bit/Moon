#ifndef MOON_IMPLEMENTATIONS_POINT_LIGHT_H
#define MOON_IMPLEMENTATIONS_POINT_LIGHT_H

#include <utils/uniformSet.h>
#include <utils/texture.h>

#include <math/linearAlgebra.h>

#include <interfaces/light.h>

namespace moon::implementations {

class PointLight : public interfaces::Light {
public:
    struct Buffer {
        alignas(16) math::vec4 position;
        alignas(16) math::vec4 color;
        alignas(16) struct {
            float radius{ 10.0f };
            float powerFactor{ 10.0f };
            float dropFactor{ 1.0f };
            float _pad{ 0.0f };
        } props;
    };

    PointLight();
    Buffer& change();
    const Buffer& buffer() const;

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;

private:
    utils::UniformSet<Buffer> uniform;
    utils::Texture texture;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_POINT_LIGHT_H
