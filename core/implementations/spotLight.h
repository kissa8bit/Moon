#ifndef MOON_IMPLEMENTATIONS_SPOT_LIGHT_H
#define MOON_IMPLEMENTATIONS_SPOT_LIGHT_H

#include <utils/uniformSet.h>
#include <utils/texture.h>

#include <math/linearAlgebra.h>

#include <interfaces/light.h>

namespace moon::implementations {

class SpotLight : public interfaces::Light {
public:
    enum Type {
        circle,
        square
    };

    struct Buffer {
        alignas(16) math::mat4 proj;
        alignas(16) math::mat4 view;
        alignas(16) math::vec4 color;
        alignas(16) struct {
            float innerFraction{ 1.0f };
            float exponent{ 4.0f };
            float powerFactor{ 10.0f };
            float dropFactor{ 1.0f };
        }props;
    };

    SpotLight(Type type);
    Buffer& change();
    const Buffer& buffer() const;

    void setTexture(const std::filesystem::path& texturePath);
    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;
    std::optional<math::Frustum> frustum() const override;
    bool isVisibleFrom(const math::Frustum& cameraFrustum) const override;

private:
    Type type{ Type::circle };
    std::filesystem::path texturePath;
    utils::UniformSet<Buffer> uniform;
    utils::Texture texture;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_SPOT_LIGHT_H
