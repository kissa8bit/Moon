#include "plymodel.h"

#include <memory>
#include <fstream>
#include <vector>

#define TINYPLY_IMPLEMENTATION
#include "tinyply.h"

#include <utils/memory.h>
#include <utils/device.h>

#include <math/linearAlgebra.h>

namespace moon::models {

PlyModel::PlyModel(
    const std::filesystem::path& filename,
    const math::vec4& baseColorFactor,
    const math::vec4& diffuseFactor,
    const math::vec4& specularFactor,
    const float metallicFactor,
    const float roughnessFactor,
    const interfaces::Material::PbrWorkflow workflow) :
    filename(filename)
{
    type = interfaces::Model::VertexType::simple;

    auto& mat = materials.emplace_back();
    mat.baseColor.factor = baseColorFactor;
    mat.baseColor.coordSet = 1;
    mat.extensions.diffuse.factor = diffuseFactor;
    mat.extensions.specularGlossiness.factor = specularFactor;
    mat.metallicRoughness.factor[interfaces::Material::metallicIndex] = metallicFactor;
    mat.metallicRoughness.factor[interfaces::Material::roughnessIndex] = roughnessFactor;
    mat.pbrWorkflows = workflow;
}

interfaces::Material& PlyModel::material() {return materials.back();}
const interfaces::Material& PlyModel::material() const { return materials.back(); }
math::box PlyModel::boundingBox() const { return mesh.primitives.empty() ? math::box() : mesh.primitives.back().bb; }
uint32_t PlyModel::primitiveCount() const { return static_cast<uint32_t>(mesh.primitives.size()); }

void PlyModel::destroyCache() {
    cache = Cache();
}

bool PlyModel::loadFromFile(const utils::PhysicalDevice& device, const utils::CommandBuffer& commandBuffer) {
    std::ifstream file_stream(filename, std::ios::binary);
    tinyply::PlyFile file;

    if(!CHECK_M(file.parse_header(file_stream), "[ PlyModel::loadFromFile ] : fail to parse header")) return false;

    std::shared_ptr<tinyply::PlyData> verts, normals, texcoords, faces, tripstrip;
    try { verts = file.request_properties_from_element("vertex", { "x", "y", "z" });} catch (const std::exception&) {}
    try { normals = file.request_properties_from_element("vertex", { "nx", "ny", "nz" });} catch (const std::exception&) {}
    try { texcoords = file.request_properties_from_element("vertex", { "u", "v" });} catch (const std::exception&) {}
    try { faces = file.request_properties_from_element("face", { "vertex_indices" }, 3);} catch (const std::exception&) {}
    try { tripstrip = file.request_properties_from_element("tristrips", { "vertex_indices" }, 0); } catch (const std::exception&) {}

    if (!CHECK_M(!tripstrip.get(), "[ PlyModel::loadFromFile ] : tripstrip unsupported")) return false;

    file.read(file_stream);

    struct Host {
        interfaces::Indices indices;
        interfaces::SimpleVertices vertices;
    };
    Host host = { interfaces::Indices(faces ? 3 * faces->count : 0), interfaces::SimpleVertices(verts ? verts->count : 0) };
    math::box bb;

    if (faces) {
        std::memcpy(host.indices.data(), faces->buffer.get_const(), faces->buffer.size_bytes());
    } else {
        for (uint32_t i = 0; i < host.vertices.size(); i++) host.indices.push_back(i);
    }

    if(verts){
        const auto buffer = (const math::vec3*)verts->buffer.get();
        for (size_t i = 0; i < host.vertices.size(); ++i) {
            host.vertices[i].pos = buffer[i];
        }
        for (uint32_t i = 0; i < host.indices.size(); i += 3) {
            auto& vert0 = host.vertices[host.indices[i + 0]],
                & vert1 = host.vertices[host.indices[i + 1]],
                & vert2 = host.vertices[host.indices[i + 2]];
            const auto n = normalized(cross(vert1.pos - vert0.pos, vert2.pos - vert1.pos));
            vert0.normal += n; vert1.normal += n; vert2.normal += n;
        }
        for(auto& vert : host.vertices){
            vert.normal = normalized(vert.normal);
            bb.max = math::vec4(math::max(bb.max.dvec(), vert.pos), -1.0f);
            bb.min = math::vec4(math::min(bb.min.dvec(), vert.pos), -1.0f);
        }
    }

    if(normals){
        const auto buffer = (const math::vec3*)normals->buffer.get();
        for (size_t index = 0; index < host.vertices.size(); ++index) {
            host.vertices[index].normal = buffer[index];
        }
    }

    if(texcoords){
        const auto buffer = (const math::vec2*)texcoords->buffer.get();
        for (size_t index = 0; index < host.vertices.size(); ++index) {
            host.vertices[index].uv0 = buffer[index];
        }
    }

    const auto& emptyTex = textures[-1] = utils::Texture::createEmpty(device, commandBuffer);
    material().baseColor.texture = &emptyTex;
    material().metallicRoughness.texture = &emptyTex;
    material().normal.texture = &emptyTex;
    material().occlusion.texture = &emptyTex;
    material().emissive.texture = &emptyTex;
    material().extensions.specularGlossiness.texture = &emptyTex;
    material().extensions.diffuse.texture = &emptyTex;

    mesh.primitives.push_back(
        interfaces::Primitive({0, (uint32_t)host.indices.size()}, &material(), bb)
    );

    vertices = utils::createDeviceBuffer(device, commandBuffer, host.vertices, utils::Buffer::vertices, cache.vertices);
    indices = utils::createDeviceBuffer(device, commandBuffer, host.indices, utils::Buffer::indices, cache.indices);

    dummy.skeleton.deviceBuffer = utils::Buffer(device, sizeof(math::mat4), utils::Buffer::uniform, utils::Buffer::Place::host);
    utils::Memory::instance().nameMemory(dummy.skeleton.deviceBuffer, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", plyModel::loadFromFile, uniformBuffer");
    dummy.skeleton.deviceBuffer.copy(&dummy.skeleton.hostBuffer);

    dummy.morphWeights.deviceBuffer = utils::Buffer(device, sizeof(uint32_t) * 4, utils::Buffer::uniform, utils::Buffer::Place::host);
    dummy.morphWeights.deviceBuffer.copy(&dummy.morphWeights.hostBuffer);

    interfaces::MorphDeltas::Header morphDeltasHeader{};
    mesh.primitives.back().morphDeltas.deviceBuffer = utils::Buffer(device, sizeof(interfaces::MorphDeltas::Header), utils::Buffer::storage, utils::Buffer::Place::host);
    mesh.primitives.back().morphDeltas.deviceBuffer.copy(&morphDeltasHeader);

    return true;
}

void PlyModel::createDescriptors(const utils::Device& device) {
    dummy.skeleton.createDescriptors(device);
    dummy.morphWeights.createDescriptors(device);
    material().createDescriptors(device);
    mesh.primitives.back().morphDeltas.createDescriptors(device);
}

void PlyModel::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool)
{
    bool loaded = false;
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        loaded = loadFromFile(device, commandBuffer);
    });
    destroyCache();
    if (loaded) createDescriptors(device.device());
}

void PlyModel::render(uint32_t, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive) const {
    commandBuffer.bindVertexBuffer(vertices);
    commandBuffer.bindIndexBuffer(indices, utils::IndexType::uint32);
    auto descriptors = descriptorSets;
    descriptors.push_back(dummy.skeleton.descriptors.at(commandBuffer));
    descriptors.push_back(dummy.morphWeights.descriptors.at(commandBuffer));
    mesh.render(commandBuffer, pipeline, descriptors, firstPrimitive);
}

void PlyModel::renderBB(uint32_t, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets) const {
    auto descriptors = descriptorSets;
    descriptors.push_back(dummy.skeleton.descriptors.at(commandBuffer));
    mesh.renderBB(commandBuffer, pipeline, descriptors);
}

std::vector<interfaces::Animation*> PlyModel::animations(uint32_t instanceNumber) {
    return {};
}

}
