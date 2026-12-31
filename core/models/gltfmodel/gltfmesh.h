#ifndef MOON_MODELS_GLTFMODEL_MESH_H
#define MOON_MODELS_GLTFMODEL_MESH_H

#include <algorithm>
#include <vector>

#include <math/linearAlgebra.h>

#include <interfaces/model.h>

namespace moon::models {

struct GltfMesh : public interfaces::Mesh {
    std::vector<math::box> jointBoxes;      // of all the joints the vertices name: of the vertices each one moves

    void addToJointBoxes(const interfaces::Vertex& vertex) {
        const auto& joints = vertex.joint;
        if (joints[0] < 0.0f) return;

        const size_t count = 1 + static_cast<size_t>(std::max({ joints[0], joints[1], joints[2], joints[3] }));
        if (jointBoxes.size() < count) jointBoxes.resize(count);
        auto& box = jointBoxes[static_cast<size_t>(joints[0])];
        box.max = math::vec4(math::max(box.max.dvec(), vertex.pos), 1.0f);
        box.min = math::vec4(math::min(box.min.dvec(), vertex.pos), 1.0f);
    }

    void renderJointBB(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const interfaces::MeshPlace& place) const {
        for (uint32_t i = 0; i < jointBoxes.size(); i++) {
            const auto& box = jointBoxes[i];
            if (box.min[0] > box.max[0]) continue;      // it moves nothing
            pipeline.pushConstants(commandBuffer, interfaces::BoxConstants{ box, place.firstMatrix + i });
            commandBuffer.draw(24);
        }
    }
};

using GltfMeshes = std::vector<GltfMesh>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MESH_H
