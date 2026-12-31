#include "mesh.h"

#include <cstddef>
#include <string>

#include <utils/operations.h>

namespace moon::models {

static_assert(offsetof(Primitive::Constants, place) == 112 && sizeof(Primitive::Constants) == 128,
    "the shaders take them by these offsets, and more than 128 bytes not every device has");

void InstanceData::create(const utils::PhysicalDevice& device, const utils::Buffer& morphDeltas, const Materials& materials, uint32_t imageCount) {
    // a buffer can not be empty
    if (matrices.empty()) matrices.resize(1);
    if (weights.empty()) weights.resize(1);

    matrixBuffer = utils::UniformBuffer(device, imageCount, sizeof(math::mat4) * matrices.size());
    weightBuffer = utils::UniformBuffer(device, imageCount, sizeof(float) * weights.size());

    auto& pool = device.device().descriptorPool(utils::DescriptorPoolType::Models);
    for (const auto& material : materials) {
        const auto& materialSets = sets[&material] = pool.allocate(bindings(), imageCount);
        for (uint32_t i = 0; i < imageCount; i++) {
            materialSets.write(i, { matrixBuffer.buffers().at(i), weightBuffer.buffers().at(i), morphDeltas });
            materialSets.write(i, material.textures(), 3);
        }
    }
}

void InstanceData::raiseFlags() {
    matrixBuffer.raiseFlags();
    weightBuffer.raiseFlags();
}

void InstanceData::update(const utils::FrameCommandBuffer& commandBuffer) {
    matrixBuffer.update(commandBuffer, matrices.data());
    weightBuffer.update(commandBuffer, weights.data());
}

utils::Bindings InstanceData::bindings() {
    const utils::Binding buffer{ utils::Binding::storageBuffer, utils::Binding::vertex };
    const utils::Binding texture{ utils::Binding::texture, utils::Binding::fragment };
    return { buffer, buffer, buffer, texture, texture, texture, texture, texture };     // in the order they are written above
}

void Mesh::render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets,
                  const InstanceData& data, const MeshPlace& place, uint32_t firstPrimitive) const {
    for (uint32_t i = 0; i < primitives.size(); i++) {
        const auto& primitive = primitives[i];
        if (!CHECK_M(primitive.material, std::string("[ Mesh::render ] material is nullptr"))) continue;

        auto descriptors = descriptorSets;
        descriptors.push_back(data.getDescriptorSet(commandBuffer, primitive.material));
        pipeline.bindDescriptorSets(commandBuffer, descriptors);

        pipeline.pushConstants(commandBuffer, Primitive::Constants{ primitive.material->buffer(firstPrimitive + i), place, primitive.morphTargets });
        commandBuffer.drawIndexed(primitive.indices.count, primitive.indices.first);
    }
}

} // moon::models
