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
    texturePaths(texturePaths)
{}

void SkyboxObject::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = texturePaths.empty() ? utils::CubeTexture::createEmpty(device, commandBuffer) : utils::CubeTexture(texturePaths, device, device.device(), commandBuffer);
    });
    texture.destroyCache();

    uniform.create(device, utils::DescriptorPoolType::Objects, bindings(), imageCount, { texture });
}

void SkyboxObject::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniform.update(commandBuffer);
}

SkyboxObject::Buffer& SkyboxObject::change() {
    return uniform.change();
}

void SkyboxObject::setTransformation(const math::mat4& transformation) {
    change().modelMatrix = transpose(transformation);
}

} // moon::implementations