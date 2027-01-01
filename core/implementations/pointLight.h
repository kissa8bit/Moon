#ifndef MOON_IMPLEMENTATIONS_POINT_LIGHT_H
#define MOON_IMPLEMENTATIONS_POINT_LIGHT_H

#include <math/linearAlgebra.h>

#include "texturedLight.h"

namespace moon::implementations {

struct PointLightData {
    alignas(16) math::vec4 position;
    alignas(16) math::vec4 color;
    alignas(16) struct {
        float radius{ 10.0f };
        float powerFactor{ 10.0f };
        float dropFactor{ 1.0f };
        float _pad{ 0.0f };
    } props;
};

class PointLight : public TexturedLight<PointLightData> {
public:
    const interfaces::LightShaders& shaders() const override;
    void setTransformation(const math::mat4& transformation);

private:
    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_POINT_LIGHT_H
