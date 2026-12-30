#ifndef MOON_INTERFACES_CAMERA_H
#define MOON_INTERFACES_CAMERA_H

#include <math/linearAlgebra.h>

#include "sceneElement.h"

namespace moon::interfaces {

class Camera : public SceneElement {
public:
    // of the image it is drawn into, in pixels
    virtual void setViewport(float width, float height) = 0;
    // whether any of the box may be seen; what has no box gives an empty one and is always seen
    virtual bool isVisible(const math::box& worldBox) const = 0;

    static utils::Bindings bindings();
};

} // moon::interfaces

#endif // MOON_INTERFACES_CAMERA_H
