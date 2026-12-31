#ifndef MOON_MODELS_GLTFMODEL_H
#define MOON_MODELS_GLTFMODEL_H

#include <filesystem>
#include <string>
#include <vector>

#include <interfaces/animated.h>
#include <interfaces/model.h>

#include <utils/buffer.h>

#include <math/linearAlgebra.h>

#include "gltfmodel/gltfmesh.h"
#include "gltfmodel/instance.h"
#include "gltfmodel/animation.h"
#include "gltfmodel/tinyGLTF.h"
#include "material.h"

namespace moon::models {

class GltfModel : public interfaces::Model, public interfaces::Animated {
private:
    std::filesystem::path filename;
    utils::Buffer vertices, indices, morphDeltas;
    utils::Textures textures;
    Materials materials;
    bool animated{ false };     // or it stands still: the vertices and the shaders are simpler then
    GltfMeshes meshes;
    NodeTree tree;
    Clips clips;
    std::vector<std::string> m_morphTargetNames;

    // their number does not change: the animations keep pointers to them
    Instances instances;
    std::vector<GltfAnimations> instanceAnimations;

    struct Cache {
        utils::Buffer vertices;
        utils::Buffer indices;
        utils::Buffer morphDeltas;
    } cache;

    bool loadFromFile(const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer, uint32_t imageCount);
    template <typename VertexT>
    bool loadMeshes(const tinygltf::Model& gltfModel, const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer);
    // return where each node of the file is in the tree
    std::vector<uint32_t> loadNodes(const tinygltf::Model& gltfModel);
    void loadAnimations(const tinygltf::Model& gltfModel, const std::vector<uint32_t>& places);
    void loadMaterials(const tinygltf::Model& gltfModel, const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer);

    void destroyCache();

public:
    GltfModel(std::filesystem::path filename, uint32_t instanceCount = 1);

    const interfaces::ObjectShaders& shaders() const override;

    uint32_t animationCount() const override;
    std::string_view animationName(uint32_t index) const override;
    interfaces::Animation& animation(uint32_t instanceNumber, uint32_t index) override;

    math::box boundingBox() const override;
    std::vector<interfaces::PlacedBox> boxes(uint32_t instanceNumber) const override;
    uint32_t primitiveCount() const override;

    uint32_t morphTargetCount() const override;
    std::vector<std::string> morphTargetNames() const override;
    float getMorphWeight(uint32_t instanceNumber, uint32_t targetIndex) const override;
    void setMorphWeight(uint32_t instanceNumber, uint32_t targetIndex, float weight) override;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer) override;
    void render(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive = 0) const override;
};

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_H
