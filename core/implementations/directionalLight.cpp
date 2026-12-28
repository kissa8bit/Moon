#include "directionalLight.h"

#include <utils/operations.h>

namespace moon::implementations {

DirectionalLight::DirectionalLight()
    : Light(interfaces::LightMask(interfaces::LightType::directional)), uniformBuffer(&hostBuffer, sizeof(hostBuffer))
{}

void DirectionalLight::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);

    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = utils::Texture::createEmpty(device, commandBuffer);
    });
    texture.destroyCache();

    createDescriptors(device, imageCount);
}

void DirectionalLight::setEnable(bool enable) { enabled = enable; }
bool DirectionalLight::isEnable() const { return enabled; }

void DirectionalLight::render(
    const utils::FrameCommandBuffer& commandBuffer,
    const utils::vkDefault::DescriptorSets& descriptorSet,
    VkPipelineLayout pipelineLayout,
    VkPipeline pipeline)
{
    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    utils::vkDefault::DescriptorSets descriptors = descriptorSet;
    descriptors.push_back(descriptorSets.at(commandBuffer.resourceIndex().get()));
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, static_cast<uint32_t>(descriptors.size()), descriptors.data(), 0, nullptr);
    if (enabled) {
        vkCmdDraw(commandBuffer, 3, 1, 0, 0);
    }
}

void DirectionalLight::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniformBuffer.update(commandBuffer);
}

void DirectionalLight::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptorSets = device.device().descriptorPool(utils::DescriptorPoolType::Lights).allocate(&interfaces::Light::createDescriptorSetLayout, imageCount);

    for (size_t i = 0; i < imageCount; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptorSets.at(i), uniformBuffer.device.at(i).descriptorBufferInfo());
        WRITE_DESCRIPTOR(writes, descriptorSets.at(i), texture.descriptorImageInfo());
        utils::descriptorSet::update(device.device(), writes);
    }
}

utils::Buffers& DirectionalLight::buffers() {
    return uniformBuffer.device;
}

DirectionalLight::Buffer& DirectionalLight::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

const DirectionalLight::Buffer& DirectionalLight::buffer() const {
    return hostBuffer;
}

void DirectionalLight::setTransformation(const math::mat4& transformation) {
    buffer(true).view = transpose(inverse(transformation));
}

} // moon::implementations
