#ifndef MOON_MODELS_PRIMITIVES_H
#define MOON_MODELS_PRIMITIVES_H

#include <interfaces/primitiveModel.h>

#include <math/linearAlgebra.h>

namespace moon::models {

// Analytic geometric primitives: no vertex or index buffers, the geometry is built by the shaders
// from the object uniform buffer (transformation and shape parameters, see entities::PrimitiveObject).
// One model describes the kind of shape and its material and may be shared by any number of objects.
class ShapeModel : public interfaces::PrimitiveModel {
public:
    // the material is recorded into the command buffers, changes need them to be recorded again
    interfaces::PrimitiveMaterial& material();
    interfaces::PrimitiveType primitiveType() const override;

    std::vector<interfaces::Animation*> animations(uint32_t instanceNumber) override;

    void create(const utils::PhysicalDevice& device, VkCommandPool commandPool) override;
    void render(uint32_t instanceNumber, VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, const utils::vkDefault::DescriptorSets& descriptorSets, uint32_t* primitiveCount = nullptr) const override;
    void renderBB(uint32_t instanceNumber, VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, const utils::vkDefault::DescriptorSets& descriptorSets) const override;

protected:
    ShapeModel(interfaces::PrimitiveType shapeType, uint32_t vertexCount, const interfaces::PrimitiveMaterial& material);

private:
    interfaces::PrimitiveType shapeType;
    interfaces::PrimitiveMaterial surfaceMaterial;
    uint32_t vertexCount{ 0 };
};

// Flat band in the local XY plane with a cut out sector centred on the local +X axis,
// shaded as the upper half of a tube.
// shape: x - radius, y - tube radius, z - half angle of the gap in radians,
//        w - radius the surface pattern is attached to, so that it does not slide
//            when the radius changes (0 - use the current radius).
class RingModel : public ShapeModel {
public:
    // must match RING_SEGMENTS in shaders/base/ring.vert
    static constexpr uint32_t segments = 128;

    RingModel(const interfaces::PrimitiveMaterial& material = {});
};

// Ray traced sphere centred at the object origin, supports uniform scaling only.
// shape: x - radius.
class SphereModel : public ShapeModel {
public:
    SphereModel(const interfaces::PrimitiveMaterial& material = {});
};

// Rectangle in the local XY plane facing +Z, centred at the object origin.
// shape: x - half width, y - half height.
class PlaneModel : public ShapeModel {
public:
    PlaneModel(const interfaces::PrimitiveMaterial& material = {});
};

} // moon::models

#endif // MOON_MODELS_PRIMITIVES_H
