#ifndef MOON_INTERFACES_MODEL_H
#define MOON_INTERFACES_MODEL_H

#include <vector>

#include <math/linearAlgebra.h>

#include <utils/commandPool.h>
#include <utils/pipeline.h>
#include <utils/device.h>

namespace moon::interfaces {

struct ObjectShaders;   // see objectShaders.h

// The box of a part of something, in the space of the part, and the matrix that puts it where the part is.
struct PlacedBox {
    math::box box;
    math::mat4 matrix;
};

class Model {
public:
    virtual ~Model() = default;

    // how its objects are drawn, see Object::shaders; known for sure once the model is made
    virtual const ObjectShaders& shaders() const = 0;

    virtual void create(
        const utils::PhysicalDevice&                device, 
        const utils::CommandPool&                   commandPool, 
        uint32_t                                    imageCount) = 0;

    // gives the frame what has changed in the instance: its object does it before it is drawn
    virtual void update(
        uint32_t                                    instanceNumber, 
        const utils::FrameCommandBuffer&            commandBuffer) = 0;

    virtual uint32_t primitiveCount() const = 0;

    // the primitives are numbered in order from firstPrimitive on; the passes that write no numbers give none
    virtual void render(
        uint32_t                                    instanceNumber, 
        const utils::FrameCommandBuffer&            commandBuffer, 
        const utils::Pipeline&                      pipeline, 
        const utils::DescriptorSets&                descriptorSets, 
        uint32_t                                    firstPrimitive = 0) const = 0;
    
    // of the parts of the instance as they stand now
    virtual std::vector<PlacedBox> boxes(uint32_t instanceNumber) const = 0;
    // around all of them
    math::box boundingBox(uint32_t instanceNumber = 0) const {
        math::box result;
        for (const auto& [box, matrix] : boxes(instanceNumber)) result.add(transformed(matrix, box));
        return result;
    }
};

} // moon::interfaces

#endif // MOON_INTERFACES_MODEL_H
