#ifndef MOON_IMPLEMENTATIONS_SPOT_LIGHT_H
#define MOON_IMPLEMENTATIONS_SPOT_LIGHT_H

#include <math/linearAlgebra.h>

#include "texturedLight.h"

namespace moon::implementations {

struct SpotLightData {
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

class SpotLight : public TexturedLight<SpotLightData> {
public:
    enum Type {
        circle,
        square
    };

    SpotLight(Type type);

    const interfaces::LightShaders& shaders() const override;

    void setTransformation(const math::mat4& transformation);
    math::box worldBoundingBox() const override;
    bool isVisible(const math::box& worldBox) const override;

private:
    Type type{ Type::circle };

    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_SPOT_LIGHT_H
