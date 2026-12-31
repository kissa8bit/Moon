#ifndef MOON_MODELS_GLTFMODEL_NODE_H
#define MOON_MODELS_GLTFMODEL_NODE_H

#include <limits>
#include <vector>

#include <math/linearAlgebra.h>

#include "gltfutils.h"

namespace moon::models {

// How a node stands to its parent; the animations change it.
struct Pose {
    math::vec3 translation{ 0.0f };
    math::vec3 scale{ 1.0f };
    math::quat rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
    std::vector<float> weights;     // of the morph targets of its mesh
};

using Poses = std::vector<Pose>;

struct Node {
    static constexpr uint32_t none = std::numeric_limits<uint32_t>::max();

    uint32_t parent{ none };        // its place in the list
    math::mat4 matrix{ 1.0f };      // the file gives either it or the pose
    Pose rest;

    Node(const tinygltf::Node& gltfNode, uint32_t parent) : parent(parent) {
        convert(matrix, gltfNode.matrix);
        convert(rest.translation, gltfNode.translation);
        convert(rest.rotation, gltfNode.rotation);
        convert(rest.scale, gltfNode.scale);
        rest.weights = toFloats(gltfNode.weights);
    }

    math::mat4 localMatrix(const Pose& pose) const {
        return math::translate(pose.translation) * math::rotate(pose.rotation) * math::scale(pose.scale) * matrix;
    }
};

// The parents go before their children, so one pass over the list finds the matrices of all.
using Nodes = std::vector<Node>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_NODE_H
