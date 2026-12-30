#ifndef MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H
#define MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H

#include <utils/uniformSet.h>
#include <utils/texture.h>

#include <math/linearAlgebra.h>

#include <interfaces/light.h>

namespace moon::implementations {

class DirectionalLight : public interfaces::Light {
public:
    struct Buffer {
        alignas(16) math::mat4 proj;
        alignas(16) math::mat4 view;
        alignas(16) math::vec4 color;
        alignas(16) struct {
            float pad0{ 0.0f };
            float pad1{ 0.0f };
            float powerFactor{ 10.0f };
            float dropFactor{ 0.0f };
        } props;
    };

    DirectionalLight();
    Buffer& change();
    const Buffer& buffer() const;

    void setEnable(bool enable);
    bool isEnable() const;

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;

private:
    bool enabled{ true };
    utils::UniformSet<Buffer> uniform;
    utils::Texture texture;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H
