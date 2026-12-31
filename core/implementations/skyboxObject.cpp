#include "skyboxObject.h"

#include <utils/commandPool.h>

namespace moon::implementations {

utils::Bindings SkyboxObject::bindings() {
    return {
        { utils::Binding::uniformBuffer, utils::Binding::vertex },
        { utils::Binding::texture, utils::Binding::vertex | utils::Binding::fragment },     // its mean colour is taken in the vertex shader
    };
}

SkyboxObject::SkyboxObject(const utils::vkDefault::Paths& texturePaths) : 
    UniformElement(interfaces::ObjectProperty(interfaces::ObjectProperty::enable | interfaces::ObjectProperty::skybox)), 
    texturePaths(texturePaths)
{}

void SkyboxObject::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    utils::CommandPool(device.device()).submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = texturePaths.empty() ? utils::CubeTexture::createEmpty(device, commandBuffer) : utils::CubeTexture(texturePaths, device, commandBuffer);
    });
    texture.destroyCache();

    uniform.create(device, utils::DescriptorPoolType::Objects, bindings(), imageCount, { texture });
}

void SkyboxObject::setTransformation(const math::mat4& transformation) {
    change().modelMatrix = transpose(transformation);
}

} // moon::implementations