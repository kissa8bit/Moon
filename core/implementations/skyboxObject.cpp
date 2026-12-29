#include "skyboxObject.h"

namespace moon::implementations {

utils::vkDefault::DescriptorSetLayout SkyboxObject::createDescriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::bufferVertexLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.back().stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;    // its mean colour is taken there
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

SkyboxObject::SkyboxObject(const utils::vkDefault::Paths& texturePaths) : 
    interfaces::Object(interfaces::ObjectMask(interfaces::ObjectType::skybox, interfaces::ObjectProperty::enable)), 
    uniformBuffer(&hostBuffer, sizeof(hostBuffer)), 
    texturePaths(texturePaths)
{}

void SkyboxObject::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptors = device.device().descriptorPool(utils::DescriptorPoolType::Objects).allocate(&createDescriptorSetLayout, imageCount);

    for (size_t i = 0; i < imageCount; i++) {
        utils::descriptorSet::Writes writes;
		WRITE_DESCRIPTOR(writes, descriptors.at(i), uniformBuffer.device.at(i).descriptorBufferInfo());
        WRITE_DESCRIPTOR(writes, descriptors.at(i), texture.descriptorImageInfo());
        utils::descriptorSet::update(device.device(), writes);
    }
}

void SkyboxObject::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);

    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = texturePaths.empty() ? utils::CubeTexture::createEmpty(device, commandBuffer) : utils::CubeTexture(texturePaths, device, device.device(), commandBuffer);
    });
    texture.destroyCache();

    createDescriptors(device, imageCount);
}

void SkyboxObject::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniformBuffer.update(commandBuffer);
}

utils::Buffers& SkyboxObject::buffers() {
    return uniformBuffer.device;
}

SkyboxObject::Buffer& SkyboxObject::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

void SkyboxObject::setTransformation(const math::mat4& transformation) {
    buffer(true).modelMatrix = transpose(transformation);
}

} // moon::implementations