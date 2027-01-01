#ifndef MOON_MODELS_SKYBOXMODEL_H
#define MOON_MODELS_SKYBOXMODEL_H

#include <interfaces/model.h>

#include <utils/device.h>
#include <utils/texture.h>

namespace moon::models {

// The sky from the six sides of a cube. Its object is always around the camera, and there is no end to it: it has no boxes.
class SkyboxModel : public interfaces::Model {
private:
    utils::vkDefault::Paths texturePaths;
    utils::CubeTexture texture;
    utils::SharedDescriptorPool::Sets descriptors;

public:
    SkyboxModel(const utils::vkDefault::Paths& texturePaths) : texturePaths(texturePaths) {}

    const interfaces::ObjectShaders& shaders() const override;

    std::vector<interfaces::PlacedBox> boxes(uint32_t) const override { return {}; }
    uint32_t primitiveCount() const override { return 0; }      // it writes no numbers

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(uint32_t, const utils::FrameCommandBuffer&) override {}
    void render(uint32_t instanceNumber, const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline, const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive = 0) const override;
};

} // moon::models

#endif // MOON_MODELS_SKYBOXMODEL_H
