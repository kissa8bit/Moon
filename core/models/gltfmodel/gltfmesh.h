#ifndef MOON_MODELS_GLTFMODEL_MESH_H
#define MOON_MODELS_GLTFMODEL_MESH_H

#include <vector>

#include <math/linearAlgebra.h>

#include "mesh.h"
#include "vertices.h"

namespace moon::models {

struct GltfMesh : public Mesh {
    // Of all the joints the vertices name: of the vertices each one moves. A vertex goes between the places its joints put it
    // to, so where they all are is around the mesh in any pose.
    std::vector<math::box> jointBoxes;

    void addToJointBoxes(const GltfAnimVertex& vertex) {
        if (vertex.joint[0] < 0.0f) return;

        for (int i = 0; i < 4; i++) {
            const auto joint = static_cast<size_t>(vertex.joint[i]);
            if (jointBoxes.size() <= joint) jointBoxes.resize(joint + 1);
            if (vertex.weight[i] > 0.0f) jointBoxes[joint].add(math::vec4(vertex.pos, 1.0f));
        }
    }

    // around the shifts each morph target gives the vertices, and the zero one
    std::vector<math::box> morphBoxes;

    // where what is in the box gets with the weights of the targets
    math::box morphed(math::box box, const float* weights) const {
        for (size_t i = 0; i < morphBoxes.size(); i++) {
            const math::vec4 one = weights[i] * morphBoxes[i].min, other = weights[i] * morphBoxes[i].max;
            box.min += math::min(one, other);
            box.max += math::max(one, other);
        }
        return box;
    }
};

using GltfMeshes = std::vector<GltfMesh>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MESH_H
