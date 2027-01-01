#ifndef MOON_MODELS_MESH_H
#define MOON_MODELS_MESH_H

#include <unordered_map>
#include <vector>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>

#include <utils/uniformBuffer.h>
#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/pipeline.h>

#include "material.h"

namespace moon::models {

// What the shaders take of an instance of a model, which is a copy of it in the scene: the matrices and the weights of all
// its meshes one after another, and the textures. Each frame has its own buffers and takes there what has changed as it is
// drawn. The same buffers are in the sets of all the materials.
class InstanceData {
private:
    utils::UniformBuffer matrixBuffer;
    utils::UniformBuffer weightBuffer;
    std::unordered_map<const Material*, utils::SharedDescriptorPool::Sets> sets;

public:
    // A mesh has the matrix of its node, or those of the joints that move it. They are transposed for the shaders.
    std::vector<math::mat4> matrices;
    std::vector<float> weights;     // of the morph targets

    // the matrices and the weights are as many as they are now; the deltas and the materials are of the model
    void create(const utils::PhysicalDevice& device, const utils::Buffer& morphDeltas, const Materials& materials, uint32_t imageCount);
    void raiseFlags();              // the matrices or the weights have changed
    void update(const utils::FrameCommandBuffer& commandBuffer);

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer, const Material* material) const { return sets.at(material).at(commandBuffer); }

    static utils::Bindings bindings();
};

// Where a mesh finds its own in the data of an instance.
struct MeshPlace {
    uint32_t firstMatrix{ 0 };
    uint32_t firstWeight{ 0 };
};

struct MorphTargets {
    uint32_t firstDelta{ 0 };       // of the vertex 0 of the model: the shaders count the vertices from it
    uint32_t count{ 0 };
};

struct Primitive {
    interfaces::Range indices;
    const Material* material{ nullptr };
    MorphTargets morphTargets;
    math::box bb;

    Primitive() = default;
    Primitive(const interfaces::Range& indices, const Material* material, math::box bb)
        : indices(indices), material(material), bb(bb)
    {}

    // the push constants it is drawn with, see models/shaders/__methods__/instance.glsl
    struct Constants {
        Material::Buffer material;
        MeshPlace place;
        MorphTargets morphTargets;
    };
};

struct Mesh {
    std::vector<Primitive> primitives;

    void render(
        const utils::FrameCommandBuffer&            commandBuffer, 
        const utils::Pipeline&                      pipeline, 
        const utils::DescriptorSets&                descriptorSets, 
        const InstanceData&                         data, 
        const MeshPlace&                            place, 
        uint32_t                                    firstPrimitive = 0) const;
};

} // moon::models

#endif // MOON_MODELS_MESH_H
