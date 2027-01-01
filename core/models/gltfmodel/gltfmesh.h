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

    void addToJointBoxes(const Vertex& vertex) {
        if (vertex.joint[0] < 0.0f) return;

        for (int i = 0; i < 4; i++) {
            const auto joint = static_cast<size_t>(vertex.joint[i]);
            if (jointBoxes.size() <= joint) jointBoxes.resize(joint + 1);
            if (vertex.weight[i] > 0.0f) jointBoxes[joint].add(math::vec4(vertex.pos, 1.0f));
        }
    }
};

using GltfMeshes = std::vector<GltfMesh>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MESH_H
