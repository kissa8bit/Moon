#include "skyboxmodel.h"

#include <filesystem>

#include <implementations/baseObject.h>
#include <interfaces/objectShaders.h>

namespace moon::models {

static utils::Bindings skyboxBindings() {
    return { { utils::Binding::texture, utils::Binding::vertex | utils::Binding::fragment } };      // its mean colour is taken in the vertex shader
}

const interfaces::ObjectShaders& SkyboxModel::shaders() const {
    static const auto shaders = [] {
        const auto compiled = [](const std::string& name) { return (std::filesystem::path(MOON_BUILD_PATH) / "spv/models/deferred" / name).string(); };

        interfaces::ObjectShaders shaders;
            shaders.sky = {
                { utils::ShaderType::Vertex, compiled("skyboxVert.spv") },
                { utils::ShaderType::Fragment, compiled("skyboxFrag.spv") }
            };
            shaders.objectBindings = { implementations::BaseObject::bindings(), skyboxBindings() };
        return shaders;
    }();
    return shaders;
}

void SkyboxModel::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t) {
    commandPool.submitOnce([&](const utils::CommandBuffer& commandBuffer) {
        texture = texturePaths.empty() ? utils::CubeTexture::createEmpty(device, commandBuffer) : utils::CubeTexture(texturePaths, device, commandBuffer);
    });
    texture.destroyCache();

    descriptors = device.device().descriptorPool(utils::DescriptorPoolType::Models).allocateOne(skyboxBindings(), { texture });
}

void SkyboxModel::render(uint32_t, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets, uint32_t) const {
    auto sets = descriptorSets;
    sets.push_back(descriptors.at(commandBuffer));
    pipeline.bindDescriptorSets(commandBuffer, sets);
    commandBuffer.draw(36);
}

} // moon::models
