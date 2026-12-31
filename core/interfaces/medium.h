#ifndef MOON_INTERFACES_MEDIUM_H
#define MOON_INTERFACES_MEDIUM_H

#include "sceneElement.h"

namespace moon::interfaces {

// What the space between the objects is filled with, one for the scene.
class Medium : public SceneElement {
public:
    // its data, for the shaders of the frame
    virtual utils::ShaderResource resource(uint32_t frame) const = 0;
};

} // moon::interfaces

#endif // MOON_INTERFACES_MEDIUM_H
