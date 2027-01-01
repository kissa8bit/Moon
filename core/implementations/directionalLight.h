#ifndef MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H
#define MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H

#include <math/linearAlgebra.h>

#include "texturedLight.h"

namespace moon::implementations {

struct DirectionalLightData {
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

class DirectionalLight : public TexturedLight<DirectionalLightData> {
public:
    const interfaces::LightShaders& shaders() const override;

    void setEnable(bool enable);
    bool isEnable() const;

    void setTransformation(const math::mat4& transformation);

private:
    bool enabled{ true };

    void render(const utils::FrameCommandBuffer& commandBuffer) const override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_DIRECTIONAL_LIGHT_H
