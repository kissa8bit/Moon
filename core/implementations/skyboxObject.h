#ifndef MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H
#define MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H

#include <utils/texture.h>

#include <math/linearAlgebra.h>

#include <interfaces/object.h>

#include "baseObject.h"

namespace moon::implementations {

struct SkyboxObjectData {
    alignas(16) math::mat4 modelMatrix;
    BaseObjectData::ColorLinearProperties base;
};

class SkyboxObject : public UniformElement<interfaces::Object, SkyboxObjectData> {
public:
    SkyboxObject(const utils::vkDefault::Paths& texturePaths);

    void setTransformation(const math::mat4& transformation);

    static utils::Bindings bindings();

private:
    utils::vkDefault::Paths texturePaths;
    utils::CubeTexture texture;

    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override;
};


} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_SKYBOX_OBJECT_H