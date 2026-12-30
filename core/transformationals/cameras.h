#ifndef MOON_TRANSFORMATIONALS_CAMERAS_H
#define MOON_TRANSFORMATIONALS_CAMERAS_H

#include <interfaces/camera.h>

#include <math/linearAlgebra.h>

#include "transformational.h"

namespace moon::transformational {

class Camera : public Transformational
{
    DEFAULT_TRANSFORMATIONAL()

protected:
    Camera() = default;

public:
    virtual ~Camera() override = default;

    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    Camera(Camera&&) = default;
    Camera& operator=(Camera&&) = default;

    DEFAULT_TRANSFORMATIONAL_OVERRIDE(Camera)
    DEFAULT_TRANSFORMATIONAL_GETTERS()
    DEFAULT_TRANSFORMATIONAL_ROTATE_XY_DECL(Camera)

    virtual interfaces::Camera* camera() = 0;

protected:
    // update() gives here where it is now
    virtual void setTransformation(const math::mat4& transformation) = 0;
};

}

#endif // MOON_TRANSFORMATIONALS_CAMERAS_H
