#ifndef MOON_INTERFACES_SCENE_ELEMENT_H
#define MOON_INTERFACES_SCENE_ELEMENT_H

#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/types.h>

namespace moon::interfaces {

// What the graphics know of all the scene is made of. The lights and the objects are many, each gives the shaders a
// descriptor set of its own; the camera and the medium are one for the scene and share a set, see SceneSets.
class SceneElement {
public:
    virtual ~SceneElement() = default;

    virtual void create(const utils::PhysicalDevice& device, uint32_t imageCount) = 0;
    // before the passes of the frame: copies what has changed
    virtual void update(const utils::FrameCommandBuffer& commandBuffer) = 0;
};

} // moon::interfaces

#endif // MOON_INTERFACES_SCENE_ELEMENT_H
