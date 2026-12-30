#ifndef MOON_MODELS_GLTFMODEL_H
#define MOON_MODELS_GLTFMODEL_H

#include <filesystem>
#include <string>
#include <vector>

#include <vulkan.h>

#include <interfaces/model.h>

#include <utils/buffer.h>
#include <utils/vkdefault.h>

#include <math/linearAlgebra.h>

#include "gltfmodel/gltfmesh.h"
#include "gltfmodel/instance.h"
#include "gltfmodel/tinyGLTF.h"

namespace moon::models {

class GltfModel : public interfaces::Model {
private:
    std::filesystem::path filename;
    Instances instances;
    GltfMeshes meshes;
    Skins skins;
    std::vector<std::string> m_animationNames;
    std::vector<std::string> m_morphTargetNames;

    struct Cache {
        utils::Buffer vertices;
        utils::Buffer indices;
        std::vector<utils::Buffer> morphDelta;
    } cache;

    bool loadFromFile(const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer);
    void loadAnimations(const tinygltf::Model& gltfModel);
    void loadMaterials(const tinygltf::Model& gltfModel, const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer);

    void createDescriptors(const utils::PhysicalDevice& device);
    void destroyCache();

public:
    GltfModel(std::filesystem::path filename, uint32_t instanceCount = 1);

    std::vector<interfaces::Animation*> animations(uint32_t instanceNumber) override;
    std::vector<std::string> animationNames() const override;

    math::box boundingBox() const override;

    uint32_t morphTargetCount() const override;
    std::vector<std::string> morphTargetNames() const override;
    float getMorphWeight(uint32_t instanceNumber, uint32_t targetIndex) const override;
    void setMorphWeight(uint32_t instanceNumber, uint32_t targetIndex, float weight) override;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool) override;
    void render(uint32_t instanceNumber, const utils::CommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::vkDefault::DescriptorSets& descriptorSets, uint32_t* primitiveCount = nullptr) const override;
    void renderBB(uint32_t instanceNumber, const utils::CommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::vkDefault::DescriptorSets& descriptorSets) const override;
};

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_H
