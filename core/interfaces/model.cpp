#include "model.h"

#include <utils/operations.h>

namespace moon::interfaces {

static_assert(offsetof(Primitive::Constants, place) == 112 && sizeof(Primitive::Constants) == 128,
    "the shaders take them by these offsets, and more than 128 bytes not every device has");

void InstanceData::create(const utils::PhysicalDevice& device, const utils::Buffer& morphDeltas, const Materials& materials, uint32_t imageCount) {
    // a buffer can not be empty
    if (matrices.empty()) matrices.resize(1);
    if (weights.empty()) weights.resize(1);

    matrixBuffer = utils::UniformBuffer(device, imageCount, sizeof(math::mat4) * matrices.size());
    weightBuffer = utils::UniformBuffer(device, imageCount, sizeof(float) * weights.size());

    auto& pool = device.device().descriptorPool(utils::DescriptorPoolType::Models);
    for (const auto& material : materials) {
        const auto& materialSets = sets[&material] = pool.allocate(bindings(), imageCount);
        for (uint32_t i = 0; i < imageCount; i++) {
            materialSets.write(i, { matrixBuffer.buffers().at(i), weightBuffer.buffers().at(i), morphDeltas });
            materialSets.write(i, material.textures(), 3);
        }
    }
}

void InstanceData::raiseFlags() {
    matrixBuffer.raiseFlags();
    weightBuffer.raiseFlags();
}

void InstanceData::update(const utils::FrameCommandBuffer& commandBuffer) {
    matrixBuffer.update(commandBuffer, matrices.data());
    weightBuffer.update(commandBuffer, weights.data());
}

utils::Bindings InstanceData::bindings() {
    const utils::Binding buffer{ utils::Binding::storageBuffer, utils::Binding::vertex };
    const utils::Binding texture{ utils::Binding::texture, utils::Binding::fragment };
    return { buffer, buffer, buffer, texture, texture, texture, texture, texture };     // in the order they are written above
}

void Mesh::renderBB(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const MeshPlace& place) const {
    for (const auto& primitive : primitives) {
        pipeline.pushConstants(commandBuffer, BoxConstants{ primitive.bb, place.firstMatrix });
        commandBuffer.draw(24);
    }
}

void Mesh::render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets,
                  const InstanceData& data, const MeshPlace& place, uint32_t firstPrimitive) const {
    for (uint32_t i = 0; i < primitives.size(); i++) {
        const auto& primitive = primitives[i];
        if (!CHECK_M(primitive.material, std::string("[ Mesh::render ] material is nullptr"))) continue;

        auto descriptors = descriptorSets;
        descriptors.push_back(data.getDescriptorSet(commandBuffer, primitive.material));
        pipeline.bindDescriptorSets(commandBuffer, descriptors);

        pipeline.pushConstants(commandBuffer, Primitive::Constants{ primitive.material->buffer(firstPrimitive + i), place, primitive.morphTargets });
        commandBuffer.drawIndexed(primitive.indices.count, primitive.indices.first);
    }
}

utils::VertexLayout SimpleVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(SimpleVertex), {
        { Format::float3, offsetof(SimpleVertex, pos) },
        { Format::float3, offsetof(SimpleVertex, normal) },
        { Format::float2, offsetof(SimpleVertex, uv0) },
    } };
}

utils::VertexLayout PBRVertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(PBRVertex), {
        { Format::float3, offsetof(PBRVertex, pos) },
        { Format::float3, offsetof(PBRVertex, normal) },
        { Format::float2, offsetof(PBRVertex, uv0) },
        { Format::float2, offsetof(PBRVertex, uv1) },
        { Format::float4, offsetof(PBRVertex, tangent) },
    } };
}

utils::VertexLayout Vertex::layout() {
    using Format = utils::VertexLayout::Format;
    return { sizeof(Vertex), {
        { Format::float3, offsetof(Vertex, pos) },
        { Format::float3, offsetof(Vertex, normal) },
        { Format::float2, offsetof(Vertex, uv0) },
        { Format::float2, offsetof(Vertex, uv1) },
        { Format::float4, offsetof(Vertex, joint) },
        { Format::float4, offsetof(Vertex, weight) },
        { Format::float4, offsetof(Vertex, tangent) },
    } };
}

Material::Material(const utils::Texture* emptyTexture) {
    baseColor = emptyTexture;
    metallicRoughness = emptyTexture;
    normal = emptyTexture;
    occlusion = emptyTexture;
    emissive = emptyTexture;
    extensions.specularGlossiness = emptyTexture;
    extensions.diffuse = emptyTexture;
}

utils::ShaderResources Material::textures() const {
    const bool metallic = pbrWorkflows == PbrWorkflow::METALLIC_ROUGHNESS;
    return {
        *(metallic ? baseColor : extensions.diffuse).texture,
        *(metallic ? metallicRoughness : extensions.specularGlossiness).texture,
        *normal.texture,
        *occlusion.texture,
        *emissive.texture
    };
}

Material::Buffer::Buffer(const Material& material, uint32_t primitive) 
    : primitive(primitive) 
{
    emissiveFactor = material.emissive.factor;
    colorTextureSet = material.baseColor.coordSet;
    normalTextureSet = material.normal.coordSet;
    occlusionTextureSet = material.occlusion.coordSet;
    emissiveTextureSet = material.emissive.coordSet;
    alphaMask = static_cast<float>(material.alphaMode);
    alphaMaskCutoff = material.alphaCutoff;
    doubleSided = material.doubleSided ? 1.0f : 0.0f;
    workflow = static_cast<float>(material.pbrWorkflows);

    switch (material.pbrWorkflows)
    {
        case interfaces::Material::PbrWorkflow::METALLIC_ROUGHNESS: {
            baseColorFactor = material.baseColor.factor;
            metallicFactor = material.metallicRoughness.factor[Material::metallicIndex];
            roughnessFactor = material.metallicRoughness.factor[Material::roughnessIndex];
            physicalDescriptorTextureSet = material.metallicRoughness.coordSet;
            break;
        }
        case interfaces::Material::PbrWorkflow::SPECULAR_GLOSSINESS: {
            physicalDescriptorTextureSet = material.extensions.specularGlossiness.coordSet;
            diffuseFactor = material.extensions.diffuse.factor;
            specularFactor = material.extensions.specularGlossiness.factor;
            break;
        }
    }
}

Material::Buffer Material::buffer(uint32_t primitive) const {
    return Buffer(*this, primitive);
}

}
