#ifndef MOON_IMPLEMENTATIONS_BASE_CAMERA_H
#define MOON_IMPLEMENTATIONS_BASE_CAMERA_H

#include <math/linearAlgebra.h>

#include <interfaces/camera.h>

#include "uniformElement.h"

namespace moon::implementations {

struct CameraData {
    alignas(16) math::mat4 view{ 1.0f };
    alignas(16) math::mat4 proj{ 1.0f };
    alignas(16) math::mat4 invViewProj{ 1.0f };
    alignas(8)  math::vec2 viewport{ 0.0f };
};

class BaseCamera : public SceneUniform<interfaces::Camera, CameraData> {
public:
    void setTransformation(const math::mat4& transformation);
    void setProjection(const math::mat4& projection);
    void setViewport(float width, float height) override;
    bool isVisible(const math::box& worldBox) const override;

private:
    using SceneUniform::change;   // the matrices go together, see setMatrices

    math::Frustum frustum;

    void setMatrices(const math::mat4& view, const math::mat4& proj);
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_BASE_CAMERA_H