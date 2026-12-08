#ifndef MOON_IMPLEMENTATIONS_PRIMITIVE_OBJECT_H
#define MOON_IMPLEMENTATIONS_PRIMITIVE_OBJECT_H

#include <utils/vkdefault.h>
#include <utils/device.h>
#include <utils/buffer.h>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>
#include <interfaces/primitiveModel.h>

#include "baseObject.h"

namespace moon::implementations {

// An object drawn analytically. Its uniform buffer starts like the one of BaseObject
// and uses the same descriptor set layout, so both share the pipeline layout.
class PrimitiveObject : public interfaces::Object {
public:
    struct Buffer : BaseObject::Buffer {
        alignas(16) math::vec4 shape{ 0.0f }; // meaning is defined by the primitive type
        alignas(4) float seed{ 0.0f };        // makes the procedural surfaces of the objects differ
        alignas(4) float patternAngle{ 0.0f };// turn of the surface pattern around the local Z axis
        alignas(4) float patternDepth{ 0.0f };// place of the surface pattern along the local Z axis
        alignas(16) math::vec4 accent{ 0.0f };// a second glow colour, the model decides where it shows
    };

    PrimitiveObject(interfaces::PrimitiveModel* model);
    Buffer& buffer(bool markDirty);

    void setTransformation(const math::mat4& transformation) override;

private:
    Buffer hostBuffer;
    utils::UniformBuffer uniformBuffer;

    void create(const utils::PhysicalDevice& device, VkCommandPool commandPool, uint32_t imageCount) override;
    void update(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) override;
    void createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount);
    utils::Buffers& buffers() override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_PRIMITIVE_OBJECT_H
