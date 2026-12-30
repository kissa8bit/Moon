#ifndef MOON_IMPLEMENTATIONS_BASE_OBJECT_H
#define MOON_IMPLEMENTATIONS_BASE_OBJECT_H

#include <utils/uniformSet.h>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>
#include <interfaces/objectShaders.h>

namespace moon::implementations {

class BaseObject : public interfaces::Object {
public:
    struct Buffer{
        struct ColorLinearProperties {
            alignas(16) math::vec4 constant{ 0.0f };
            alignas(16) math::vec4 factor{ 1.0f };
        };

        struct Outlining {
            alignas(16) math::vec4 color{ 0.0f };
            alignas(4) float width{ 0.0f };
        };

        alignas(16) math::mat4 modelMatrix;
        ColorLinearProperties base;
        ColorLinearProperties bloom;
        Outlining outlining;
    };

    BaseObject(interfaces::Model* model, uint32_t firstInstance, uint32_t instanceCount);
    Buffer& change();

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;
    math::box worldBoundingBox() const override;

    static utils::Bindings bindings();
    // of all the sets such an object is drawn with: its own one, then those of its model
    static std::vector<utils::Bindings> meshBindings();
    // how the engine draws the objects of the type in the passes by the shaders given
    static interfaces::ObjectShaders meshShaders(interfaces::ObjectType type, const utils::ShaderNames& drawing, const utils::ShaderNames& shadow = {});

private:
    utils::UniformSet<Buffer> uniform;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_BASE_OBJECT_H
