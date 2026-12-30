#ifndef MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H
#define MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H

#include <utils/uniformSet.h>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>

#include "baseObject.h"

namespace moon::implementations {

class SkyboxObject : public interfaces::Object {
public:
    struct Buffer {
        alignas(16) math::mat4 modelMatrix;
        BaseObject::Buffer::ColorLinearProperties base;
    };

    SkyboxObject(const utils::vkDefault::Paths& texturePaths);
    Buffer& change();

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }
    void setTransformation(const math::mat4& transformation) override;

    static utils::Bindings bindings();

private:
    utils::UniformSet<Buffer> uniform;

    utils::vkDefault::Paths texturePaths;
    utils::CubeTexture texture;

    void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
};


} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H