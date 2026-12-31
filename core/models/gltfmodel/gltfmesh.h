#ifndef MOON_MODELS_GLTFMODEL_MESH_H
#define MOON_MODELS_GLTFMODEL_MESH_H

#include <vector>

#include <math/linearAlgebra.h>

#include <interfaces/model.h>

namespace moon::models {

struct GltfMesh : public interfaces::Mesh {
    std::vector<math::box> jointBoxes;      // of the vertices each joint moves, its number is in w

    void addToJointBoxes(const interfaces::Vertex& vertex) {
        const int joint = static_cast<int>(vertex.joint[0]);
        if (joint < 0) return;

        if (jointBoxes.size() <= static_cast<size_t>(joint)) jointBoxes.resize(joint + 1);
        auto& box = jointBoxes[joint];
        box.max = math::vec4(math::max(box.max.dvec(), vertex.pos), static_cast<float>(joint));
        box.min = math::vec4(math::min(box.min.dvec(), vertex.pos), static_cast<float>(joint));
    }

    void renderJointBB(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets) const {
        pipeline.bindDescriptorSets(commandBuffer, descriptorSets);
        for (const auto& box : jointBoxes) {
            if (box.min[0] > box.max[0]) continue;      // it moves nothing
            pipeline.pushConstants(commandBuffer, box);
            commandBuffer.draw(24);
        }
    }
};

using GltfMeshes = std::vector<GltfMesh>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MESH_H
