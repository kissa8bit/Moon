#include "descriptorSet.h"

#include "buffer.h"
#include "texture.h"
#include "vkdefault.h"

namespace moon::utils {

namespace {

VkShaderStageFlags stageFlags(uint32_t stages) {
    VkShaderStageFlags flags = 0;
    if (stages & Binding::vertex) flags |= VK_SHADER_STAGE_VERTEX_BIT;
    if (stages & Binding::fragment) flags |= VK_SHADER_STAGE_FRAGMENT_BIT;
    if (stages & Binding::compute) flags |= VK_SHADER_STAGE_COMPUTE_BIT;
    return flags;
}

// the one the image is in while the shader reads it
VkImageLayout imageLayout(Binding::Type type) {
    switch (type) {
        case Binding::writtenTexture:
        case Binding::storageImage: return VK_IMAGE_LAYOUT_GENERAL;
        case Binding::depthAttachment: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        default: return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

}

VkDescriptorType descriptorType(Binding::Type type) {
    switch (type) {
        case Binding::uniformBuffer: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case Binding::storageBuffer: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case Binding::texture:
        case Binding::writtenTexture: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        case Binding::storageImage: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case Binding::attachment:
        case Binding::depthAttachment: return VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    }
    return VK_DESCRIPTOR_TYPE_MAX_ENUM;
}

std::vector<VkDescriptorSetLayoutBinding> layoutBindings(const Bindings& bindings) {
    std::vector<VkDescriptorSetLayoutBinding> result;
    for (const auto& [type, stages, count] : bindings) {
        result.push_back({ static_cast<uint32_t>(result.size()), descriptorType(type), count, stageFlags(stages), nullptr });
    }
    return result;
}

ShaderResource::ShaderResource() : ShaderResource(VK_NULL_HANDLE, VK_NULL_HANDLE) {}

ShaderResource::ShaderResource(const Buffer& buffer) : buffer(buffer) {}

ShaderResource::ShaderResource(const Texture& texture) : ShaderResource(texture.imageView(), texture.sampler()) {}

ShaderResource::ShaderResource(VkImageView view, VkSampler sampler) : images{ { view, sampler } } {}

ShaderResource::ShaderResource(const std::vector<ShaderResource>& array) {
    for (const auto& resource : array) images.insert(images.end(), resource.images.begin(), resource.images.end());
}

void ShaderResource::write(VkDevice device, DescriptorSet descriptorSet, uint32_t number, const Binding& binding) const {
    const VkDescriptorBufferInfo bufferInfo{ buffer, 0, VK_WHOLE_SIZE };
    std::vector<VkDescriptorImageInfo> imageInfos;
    for (const auto& [view, sampler] : images) imageInfos.push_back({ sampler, view, imageLayout(binding.type) });

    VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = descriptorSet;
        write.dstBinding = number;
        write.descriptorType = descriptorType(binding.type);
        write.descriptorCount = images.empty() ? 1 : static_cast<uint32_t>(imageInfos.size());
        write.pBufferInfo = &bufferInfo;
        write.pImageInfo = imageInfos.data();
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

} // moon::utils
