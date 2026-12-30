#include "model.h"

#include <utils/operations.h>

namespace moon::interfaces {

void MorphWeights::createDescriptorSet(VkDevice device, utils::vkDefault::DescriptorPool& descriptorPool, const utils::vkDefault::DescriptorSetLayout& descriptorSetLayout) {
    descriptorSet = descriptorPool.allocateDescriptorSet(descriptorSetLayout);
    utils::descriptorSet::Writes writes;
    utils::descriptorSet::write(writes, descriptorSet, deviceBuffer.descriptorBufferInfo());
    utils::descriptorSet::update(device, writes);
}

utils::vkDefault::DescriptorSetLayout MorphWeights::descriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::bufferVertexLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

void MorphDeltas::createDescriptorSet(VkDevice device, utils::vkDefault::DescriptorPool& descriptorPool, const utils::vkDefault::DescriptorSetLayout& descriptorSetLayout) {
    descriptorSet = descriptorPool.allocateDescriptorSet(descriptorSetLayout);
    utils::descriptorSet::Writes writes;
    WRITE_DESCRIPTOR_T(writes, descriptorSet, deviceBuffer.descriptorBufferInfo(), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    utils::descriptorSet::update(device, writes);
}

utils::vkDefault::DescriptorSetLayout MorphDeltas::descriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::storageBufferVertexLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

void Skeleton::createDescriptorSet(VkDevice device, utils::vkDefault::DescriptorPool& descriptorPool, const utils::vkDefault::DescriptorSetLayout& descriptorSetLayout) {
    if (!CHECK_M(VkBuffer(deviceBuffer) != VK_NULL_HANDLE, "[ Skeleton::createDescriptorSet ] deviceBuffer is VK_NULL_HANDLE")) return;

    descriptorSet = descriptorPool.allocateDescriptorSet(descriptorSetLayout);

    utils::descriptorSet::Writes writes;
    utils::descriptorSet::write(writes, descriptorSet, deviceBuffer.descriptorBufferInfo());
    utils::descriptorSet::update(device, writes);
}

utils::vkDefault::DescriptorSetLayout Skeleton::descriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::bufferVertexLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

void Mesh::renderBB(const utils::CommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::vkDefault::DescriptorSets& descriptorSets) const {
    for (const auto& primitive : primitives) {
        pipeline.bindDescriptorSets(commandBuffer, descriptorSets);
        pipeline.pushConstants(commandBuffer, primitive.bb);
        commandBuffer.draw(24);
    }
}

void Mesh::render(const utils::CommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::vkDefault::DescriptorSets& descriptorSets, uint32_t* primitiveCount) const {
    for (const auto& primitive : primitives) {
        if (!CHECK_M(primitive.material, std::string("[ Mesh::render ] material is nullptr"))) continue;
        const auto& material = *primitive.material;

        auto descriptors = descriptorSets;
        descriptors.push_back(material.descriptorSet);
        descriptors.push_back(primitive.morphDeltas.descriptorSet);
        pipeline.bindDescriptorSets(commandBuffer, descriptors);

        pipeline.pushConstants(commandBuffer, primitiveCount ? material.buffer((*primitiveCount)++) : material.buffer());

        if (primitive.index.range.count > 0) {
            commandBuffer.drawIndexed(primitive.index.range.count, primitive.index.range.first);
        }
        else {
            commandBuffer.draw(primitive.vertex.range.count, 1, primitive.vertex.range.first);
        }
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

void Material::createDescriptorSet(VkDevice device, utils::vkDefault::DescriptorPool& descriptorPool, const utils::vkDefault::DescriptorSetLayout& descriptorSetLayout) {
    descriptorSet = descriptorPool.allocateDescriptorSet(descriptorSetLayout);

    auto getDescriptorImageInfo = [](const utils::Texture* tex) {
        VkDescriptorImageInfo descriptorImageInfo{};
        descriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        descriptorImageInfo.imageView = tex->imageView();
        descriptorImageInfo.sampler = tex->sampler();
        return descriptorImageInfo;
    };

    VkDescriptorImageInfo baseColorTextureInfo{};
    VkDescriptorImageInfo metallicRoughnessTextureInfo{};

    switch (pbrWorkflows)
    {
        case interfaces::Material::PbrWorkflow::METALLIC_ROUGHNESS: {
            baseColorTextureInfo = getDescriptorImageInfo(baseColor.texture);
            metallicRoughnessTextureInfo = getDescriptorImageInfo(metallicRoughness.texture);
            break;
        }
        case interfaces::Material::PbrWorkflow::SPECULAR_GLOSSINESS: {
            baseColorTextureInfo = getDescriptorImageInfo(extensions.diffuse.texture);
            metallicRoughnessTextureInfo = getDescriptorImageInfo(extensions.specularGlossiness.texture);
            break;
        }
    }

    std::vector<VkDescriptorImageInfo> descriptorImageInfos = {
        baseColorTextureInfo,
        metallicRoughnessTextureInfo,
        getDescriptorImageInfo(normal.texture),
        getDescriptorImageInfo(occlusion.texture),
        getDescriptorImageInfo(emissive.texture)
    };

    utils::descriptorSet::Writes writes;
    for (const auto& info : descriptorImageInfos) {
        utils::descriptorSet::write(writes, descriptorSet, info);
    }
    utils::descriptorSet::update(device, writes);
}

utils::vkDefault::DescriptorSetLayout Material::descriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    return utils::vkDefault::DescriptorSetLayout(device, binding);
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

Material::Buffer Material::buffer() const {
    return Buffer(*this);
}

}
