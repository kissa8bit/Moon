#include "skyboxObject.h"

namespace moon::implementations {

utils::Bindings SkyboxObject::bindings() {
    return {
        { utils::Binding::uniformBuffer, utils::Binding::vertex },
        { utils::Binding::texture, utils::Binding::vertex | utils::Binding::fragment },     // its mean colour is taken in the vertex shader
    };
}

SkyboxObject::SkyboxObject(const utils::vkDefault::Paths& texturePaths) : 
    interfaces::Object(interfaces::ObjectMask(interfaces::ObjectType::skybox, interfaces::ObjectProperty::enable)), 
    uniformBuffer(&hostBuffer, sizeof(hostBuffer)), 
    texturePaths(texturePaths)
{}

void SkyboxObject::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptors = device.device().descriptorPool(utils::DescriptorPoolType::Objects).allocate(bindings(), imageCount);

    for (size_t i = 0; i < imageCount; i++) {
        descriptors.write(i, { uniformBuffer.device.at(i), texture });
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