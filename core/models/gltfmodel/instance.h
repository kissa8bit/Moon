#ifndef MOON_MODELS_GLTFMODEL_INSTANCE_H
#define MOON_MODELS_GLTFMODEL_INSTANCE_H

#include <algorithm>
#include <vector>

#include <interfaces/model.h>

#include "node.h"
#include "skin.h"

namespace moon::models {

// A mesh where a node puts it: the same mesh may stand in several nodes.
struct MeshNode {
    uint32_t node{ Node::none };
    uint32_t mesh{ 0 };
    const Skin* skin{ nullptr };
    uint32_t matrixCount{ 1 };      // one for each joint its vertices name
    interfaces::MeshPlace place;
};

using MeshNodes = std::vector<MeshNode>;

// What the instances of the model share.
struct NodeTree {
    Nodes nodes;
    Skins skins;
    MeshNodes meshNodes;            // all that is drawn
};

struct Instance {
    const NodeTree* tree{ nullptr };
    Poses poses;                    // of all the nodes
    std::vector<math::mat4> matrices;
    interfaces::InstanceData data;  // of all the mesh nodes

    void create(const utils::PhysicalDevice& device, const NodeTree& nodeTree, const utils::Buffer& morphDeltas, const interfaces::Materials& materials, uint32_t imageCount) {
        tree = &nodeTree;
        for (const auto& node : tree->nodes) poses.push_back(node.rest);
        for (const auto& meshNode : tree->meshNodes) {
            data.matrices.resize(meshNode.place.firstMatrix + meshNode.matrixCount);
            data.weights.resize(meshNode.place.firstWeight + poses[meshNode.node].weights.size());
        }
        data.create(device, morphDeltas, materials, imageCount);
        update();
    }

    // after the poses have changed
    void update() {
        matrices.resize(poses.size());
        for (size_t i = 0; i < poses.size(); i++) {
            const auto& node = tree->nodes[i];
            matrices[i] = node.localMatrix(poses[i]);
            if (node.parent != Node::none) matrices[i] = matrices[node.parent] * matrices[i];
        }
        for (const auto& [node, _, skin, matrixCount, place] : tree->meshNodes) {
            // a mesh with a skin stands where its joints are, its own node does not move it
            for (uint32_t i = 0; i < matrixCount; i++) {
                data.matrices[place.firstMatrix + i] = transpose(skin && i < skin->size() ?
                    matrices.at((*skin)[i].node) * (*skin)[i].inverseBindMatrix : matrices[node]);
            }
            std::copy(poses[node].weights.begin(), poses[node].weights.end(), data.weights.begin() + place.firstWeight);
        }
        data.raiseFlags();
    }
};

using Instances = std::vector<Instance>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_INSTANCE_H
