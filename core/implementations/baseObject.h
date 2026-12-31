#ifndef MOON_IMPLEMENTATIONS_BASE_OBJECT_H
#define MOON_IMPLEMENTATIONS_BASE_OBJECT_H

#include <math/linearAlgebra.h>

#include <interfaces/object.h>
#include <interfaces/objectShaders.h>

#include "uniformElement.h"

namespace moon::implementations {

struct BaseObjectData {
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

class BaseObject : public UniformElement<interfaces::Object, BaseObjectData> {
public:
    BaseObject(interfaces::Model* model, uint32_t instance);

    void setTransformation(const math::mat4& transformation);
    math::box worldBoundingBox() const override;

    static utils::Bindings bindings();
    // of all the sets such an object is drawn with: its own one, then those of its model
    static std::vector<utils::Bindings> meshBindings();
    // how the engine draws the objects of the type in the passes by the shaders given
    static interfaces::ObjectShaders meshShaders(interfaces::ObjectType type, const utils::ShaderNames& drawing, const utils::ShaderNames& shadow = {});

private:
    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_BASE_OBJECT_H
