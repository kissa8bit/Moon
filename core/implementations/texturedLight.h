#ifndef MOON_IMPLEMENTATIONS_TEXTURED_LIGHT_H
#define MOON_IMPLEMENTATIONS_TEXTURED_LIGHT_H

#include <filesystem>

#include <utils/commandPool.h>
#include <utils/texture.h>

#include <interfaces/light.h>

#include "uniformElement.h"

namespace moon::implementations {

// The sets of all the lights are alike, with a texture: an empty one if the light has none of its own.
template<typename Data>
class TexturedLight : public UniformElement<interfaces::Light, Data> {
public:
    using UniformElement<interfaces::Light, Data>::UniformElement;

    // before the light is bound to the graphics
    void setTexture(const std::filesystem::path& path) { texturePath = path; }

private:
    std::filesystem::path texturePath;
    utils::Texture texture;

    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override {
        utils::CommandPool(device.device()).submitOnce([&](const utils::CommandBuffer& commandBuffer) {
            texture = texturePath.empty() ? utils::Texture::createEmpty(device, commandBuffer) : utils::Texture(texturePath, device, commandBuffer);
        });
        texture.destroyCache();

        this->uniform.create(device, utils::DescriptorPoolType::Lights, interfaces::Light::bindings(), imageCount, { texture });
    }

    void setDepthMap(const utils::DepthMap& depthMap) override {
        const auto& images = depthMap.attachments();
        for (uint32_t i = 0; i < images.count(); i++) this->uniform.write(i, { images.resource(i) }, 2);
    }
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_TEXTURED_LIGHT_H
