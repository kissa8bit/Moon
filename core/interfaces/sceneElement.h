#ifndef MOON_INTERFACES_SCENE_ELEMENT_H
#define MOON_INTERFACES_SCENE_ELEMENT_H

#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/types.h>

namespace moon::interfaces {

// What the graphics know of all the scene is made of, be it a camera, a medium, a light or an object: it gives the shaders
// a descriptor set with its data.
class SceneElement {
public:
    virtual ~SceneElement() = default;

    virtual const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const = 0;
    virtual void create(const utils::PhysicalDevice& device, uint32_t imageCount) = 0;
    // before the passes of the frame: copies what has changed
    virtual void update(const utils::FrameCommandBuffer& commandBuffer) = 0;
};

} // moon::interfaces

#endif // MOON_INTERFACES_SCENE_ELEMENT_H
