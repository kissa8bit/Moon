#ifndef MOON_MODELS_GLTFMODEL_INSTANCE_H
#define MOON_MODELS_GLTFMODEL_INSTANCE_H

#include <vector>

#include "node.h"
#include "skin.h"
#include "gltfskeleton.h"
#include "gltfmorph.h"

namespace moon::models {

// A mesh where a node puts it: the same mesh may stand in several nodes.
struct MeshNode {
    uint32_t node{ Node::none };
    uint32_t mesh{ 0 };
    const Skin* skin{ nullptr };
};

using MeshNodes = std::vector<MeshNode>;

// What the instances of the model share.
struct NodeTree {
    Nodes nodes;
    Skins skins;
    MeshNodes meshNodes;            // all that is drawn
};

struct Instance {
    struct Buffers {
        GltfSkeleton skeleton;
        GltfMorphWeight morphWeight;
    };

    const NodeTree* tree{ nullptr };
    Poses poses;                    // of all the nodes
    std::vector<math::mat4> matrices;
    std::vector<Buffers> buffers;   // of all the mesh nodes

    void create(const utils::PhysicalDevice& device, const NodeTree& nodeTree) {
        tree = &nodeTree;
        for (const auto& node : tree->nodes) poses.push_back(node.rest);
        for (const auto& [node, _, skin] : tree->meshNodes) {
            buffers.push_back({ GltfSkeleton(device, skin ? skin->size() : 0), GltfMorphWeight(device, poses[node].weights.size()) });
        }
        update();
    }

    // the buffers after the poses have changed
    void update() {
        matrices.resize(poses.size());
        for (size_t i = 0; i < poses.size(); i++) {
            const auto& node = tree->nodes[i];
            matrices[i] = node.localMatrix(poses[i]);
            if (node.parent != Node::none) matrices[i] = matrices[node.parent] * matrices[i];
        }
        for (size_t i = 0; i < buffers.size(); i++) {
            const auto& [node, _, skin] = tree->meshNodes[i];
            skin ? buffers[i].skeleton.update(*skin, matrices) : buffers[i].skeleton.update(matrices[node]);
            buffers[i].morphWeight.update(poses[node].weights);
        }
    }
};

using Instances = std::vector<Instance>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_INSTANCE_H
