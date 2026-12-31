#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define STBI_MSC_SECURE_CRT

#include <algorithm>

#include <utils/operations.h>
#include <utils/device.h>

#include "gltfmodel.h"
#include "gltfutils.h"
#include "loadVertices.h"
#include "meshShaders.h"

namespace moon::models {

namespace {

uint32_t morphTargetCountOf(const tinygltf::Mesh& mesh) {
    return mesh.primitives.empty() ? 0 : static_cast<uint32_t>(mesh.primitives.front().targets.size());
}

}

GltfModel::GltfModel(std::filesystem::path filename, uint32_t instanceCount) :
    filename(filename), instances(instanceCount)
{}

const interfaces::ObjectShaders& GltfModel::shaders() const {
    static const auto still = meshShaders("PBR", interfaces::PBRVertex::layout());
    static const auto moving = meshShaders("", interfaces::Vertex::layout());
    return animated ? moving : still;
}

void GltfModel::destroyCache() {
    for(auto& [_, texture] : textures) texture.destroyCache();
    cache = Cache();
}

bool GltfModel::loadFromFile(const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer, uint32_t imageCount) {
    tinygltf::Model gltfModel;
    tinygltf::TinyGLTF gltfContext;
    std::string error{}, warning{};
    const auto loadFileMethod = filename.extension() == ".glb" ? &tinygltf::TinyGLTF::LoadBinaryFromFile : &tinygltf::TinyGLTF::LoadASCIIFromFile;
    const auto loadSuccess = (gltfContext.*loadFileMethod)(&gltfModel, &error, &warning, filename.string(), tinygltf::SectionCheck::REQUIRE_VERSION);

    if (!CHECK_M(loadSuccess, "[ GltfModel::loadFromFile ] fail to load file")) return loadSuccess;

    loadMaterials(gltfModel, device, commandBuffer);

    animated = !gltfModel.animations.empty() || !gltfModel.skins.empty() ||
        std::any_of(gltfModel.meshes.begin(), gltfModel.meshes.end(), [](const auto& mesh) { return morphTargetCountOf(mesh) > 0; });

    if (!(animated ? loadMeshes<interfaces::Vertex>(gltfModel, device, commandBuffer) : loadMeshes<interfaces::PBRVertex>(gltfModel, device, commandBuffer))) return false;

    const auto places = loadNodes(gltfModel);
    for (auto& instance : instances) instance.create(device, tree, morphDeltas, materials, imageCount);
    loadAnimations(gltfModel, places);

    return true;
}

template <typename VertexT>
bool GltfModel::loadMeshes(const tinygltf::Model& gltfModel, const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer) {
    std::vector<VertexT> hostVertices;
    interfaces::Indices hostIndices;
    std::vector<math::vec4> hostDeltas;

    for (const auto& gltfMesh : gltfModel.meshes) {
        auto& mesh = meshes.emplace_back();
        for (const auto& gltfPrimitive : gltfMesh.primitives) {
            const auto position = gltfPrimitive.attributes.find("POSITION");
            if (position == gltfPrimitive.attributes.end()) continue;

            const uint32_t firstVertex = static_cast<uint32_t>(hostVertices.size()), firstIndex = static_cast<uint32_t>(hostIndices.size());
            loadPrimitive(gltfModel, gltfPrimitive, hostVertices, hostIndices);
            const uint32_t vertexCount = static_cast<uint32_t>(hostVertices.size()) - firstVertex, indexCount = static_cast<uint32_t>(hostIndices.size()) - firstIndex;

            const auto* material = isValid(gltfPrimitive.material) ? &materials.at(gltfPrimitive.material) : &materials.back();
            math::box box;
            if (const auto& accessor = gltfModel.accessors.at(position->second); accessor.minValues.size() == 3 && accessor.maxValues.size() == 3) {
                box = { math::vec4(toVector3f(accessor.minValues), 1.0f), math::vec4(toVector3f(accessor.maxValues), 1.0f) };
            }

            auto& primitive = mesh.primitives.emplace_back(interfaces::Range{ firstIndex, indexCount }, material, box);
            const uint32_t targetCount = static_cast<uint32_t>(gltfPrimitive.targets.size());
            // may go below zero and around: with the numbers of its own vertices it comes back
            primitive.morphTargets = { static_cast<uint32_t>(hostDeltas.size()) - 2 * targetCount * firstVertex, targetCount };
            loadMorphDeltas(gltfModel, gltfPrimitive, vertexCount, hostDeltas);

            if constexpr (std::is_same_v<VertexT, interfaces::Vertex>) {
                for (uint32_t i = firstVertex; i < hostVertices.size(); i++) mesh.addToJointBoxes(hostVertices[i]);
            }
        }

        if (m_morphTargetNames.empty() && morphTargetCountOf(gltfMesh) > 0 && gltfMesh.extras.Has("targetNames")) {
            const auto& names = gltfMesh.extras.Get("targetNames");
            for (size_t i = 0; i < names.ArrayLen(); i++) m_morphTargetNames.push_back(names.Get(static_cast<int>(i)).Get<std::string>());
        }
    }

    if (hostVertices.empty()) return false;

    vertices = utils::createDeviceBuffer(device, commandBuffer, hostVertices, utils::Buffer::vertices, cache.vertices);
    indices = utils::createDeviceBuffer(device, commandBuffer, hostIndices, utils::Buffer::indices, cache.indices);
    if (hostDeltas.empty()) hostDeltas.resize(1);       // a buffer can not be empty
    morphDeltas = utils::createDeviceBuffer(device, commandBuffer, hostDeltas, utils::Buffer::storage, cache.morphDeltas);
    return true;
}

std::vector<uint32_t> GltfModel::loadNodes(const tinygltf::Model& gltfModel) {
    const auto& gltfNodes = gltfModel.nodes;

    // the file has the nodes in any order and names the children of each
    std::vector<uint32_t> parents(gltfNodes.size(), Node::none);
    for (uint32_t i = 0; i < gltfNodes.size(); i++) {
        for (const int child : gltfNodes[i].children) parents.at(child) = i;
    }
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < gltfNodes.size(); i++) {
        if (parents[i] == Node::none) order.push_back(i);
    }
    std::vector<uint32_t> places(gltfNodes.size(), Node::none);
    for (uint32_t place = 0; place < order.size(); place++) {
        const uint32_t i = order[place];
        places[i] = place;
        tree.nodes.emplace_back(gltfNodes[i], parents[i] == Node::none ? Node::none : places[parents[i]]);
        order.insert(order.end(), gltfNodes[i].children.begin(), gltfNodes[i].children.end());
    }

    for (const auto& gltfSkin : gltfModel.skins) {
        auto& skin = tree.skins.emplace_back();
        for (const int node : gltfSkin.joints) skin.push_back({ places.at(node) });
        if (isInvalid(gltfSkin.inverseBindMatrices)) continue;

        const GltfBufferExtractor<const math::mat4*> matrices(gltfModel, gltfSkin.inverseBindMatrices);
        if (!CHECK_M(skin.size() <= matrices.count, "[ GltfModel::loadNodes ] : not all the joints have inverseBindMatrices")) continue;
        for (size_t i = 0; i < skin.size(); i++) skin[i].inverseBindMatrix = transpose(matrices.data[i]);
    }

    interfaces::MeshPlace place;
    for (uint32_t i = 0; i < gltfNodes.size(); i++) {
        const auto& gltfNode = gltfNodes[i];
        if (isInvalid(gltfNode.mesh)) continue;

        const Skin* skin = isValid(gltfNode.skin) ? &tree.skins.at(gltfNode.skin) : nullptr;
        const size_t matrixCount = std::max({ size_t(1), skin ? skin->size() : 0, meshes.at(gltfNode.mesh).jointBoxes.size() });
        tree.meshNodes.push_back({ places[i], static_cast<uint32_t>(gltfNode.mesh), skin, static_cast<uint32_t>(matrixCount), place });

        const auto& gltfMesh = gltfModel.meshes.at(gltfNode.mesh);
        auto& weights = tree.nodes[places[i]].rest.weights;
        if (weights.empty()) weights = toFloats(gltfMesh.weights);
        weights.resize(morphTargetCountOf(gltfMesh), 0.0f);

        place.firstMatrix += static_cast<uint32_t>(matrixCount);
        place.firstWeight += static_cast<uint32_t>(weights.size());
    }
    return places;
}

math::box GltfModel::boundingBox() const {
    if (instances.empty()) return {};
    math::box result;
    for (const auto& meshNode : tree.meshNodes) {
        const auto& matrix = instances.front().matrices[meshNode.node];
        for (const auto& prim : meshes[meshNode.mesh].primitives) {
            if (prim.bb.min[0] > prim.bb.max[0]) continue;
            for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++) {
                const math::vec4 corner{
                    (i == 0) ? prim.bb.min[0] : prim.bb.max[0],
                    (j == 0) ? prim.bb.min[1] : prim.bb.max[1],
                    (k == 0) ? prim.bb.min[2] : prim.bb.max[2],
                    1.0f
                };
                const auto wc = matrix * corner;
                result.min = math::min(result.min, wc);
                result.max = math::max(result.max, wc);
            }
        }
    }
    return result;
}

uint32_t GltfModel::primitiveCount() const {
    size_t count = 0;
    for (const auto& meshNode : tree.meshNodes) count += meshes[meshNode.mesh].primitives.size();
    return static_cast<uint32_t>(count);
}

uint32_t GltfModel::morphTargetCount() const {
    for (const auto& node : tree.nodes) {
        if (!node.rest.weights.empty()) return static_cast<uint32_t>(node.rest.weights.size());
    }
    return 0;
}

std::vector<std::string> GltfModel::morphTargetNames() const {
    return m_morphTargetNames;
}

float GltfModel::getMorphWeight(uint32_t instanceNumber, uint32_t targetIndex) const {
    if (instanceNumber >= instances.size()) return 0.0f;
    for (const auto& pose : instances[instanceNumber].poses) {
        if (targetIndex < pose.weights.size()) return pose.weights[targetIndex];
    }
    return 0.0f;
}

void GltfModel::setMorphWeight(uint32_t instanceNumber, uint32_t targetIndex, float weight) {
    if (instanceNumber >= instances.size()) return;
    auto& instance = instances[instanceNumber];
    for (auto& pose : instance.poses) {
        if (targetIndex < pose.weights.size()) pose.weights[targetIndex] = weight;
    }
    instance.update();
}

void GltfModel::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    bool loaded = false;
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        loaded = loadFromFile(device, commandBuffer, imageCount);
    });
    destroyCache();
    CHECK_M(loaded, "[ GltfModel::create ] failed to load model: " + filename.string());
}

void GltfModel::update(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer) {
    instances.at(instanceNumber).data.update(commandBuffer);
}

void GltfModel::render(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive) const {
    if (!vertices) return;
    commandBuffer.bindVertexBuffer(vertices);
    commandBuffer.bindIndexBuffer(indices, utils::IndexType::uint32);

    const auto& data = instances.at(instanceNumber).data;
    for (const auto& meshNode : tree.meshNodes) {
        const auto& mesh = meshes[meshNode.mesh];
        mesh.render(commandBuffer, pipeline, descriptorSets, data, meshNode.place, firstPrimitive);
        firstPrimitive += static_cast<uint32_t>(mesh.primitives.size());
    }
}

void GltfModel::renderBB(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets) const {
    if (!vertices) return;
    auto descriptors = descriptorSets;
    descriptors.push_back(instances.at(instanceNumber).data.getDescriptorSet(commandBuffer, &materials.front()));    // any has the matrices
    pipeline.bindDescriptorSets(commandBuffer, descriptors);
    for (const auto& meshNode : tree.meshNodes) {
        const auto& mesh = meshes[meshNode.mesh];
        meshNode.skin ? mesh.renderJointBB(commandBuffer, pipeline, meshNode.place) : mesh.renderBB(commandBuffer, pipeline, meshNode.place);
    }
}

std::vector<std::string> GltfModel::animationNames() const {
    std::vector<std::string> names;
    for (const auto& clip : clips) names.push_back(clip.name);
    return names;
}

std::vector<interfaces::Animation*> GltfModel::animations(uint32_t instanceNumber) {
    std::vector<interfaces::Animation*> pointers;
    if (!instanceAnimations.empty()) {
        for (auto& animation : instanceAnimations.at(instanceNumber)) pointers.push_back(&animation);
    }
    return pointers;
}

} // moon::models
