#ifndef MOON_INTERFACES_OBJECT_SHADERS_H
#define MOON_INTERFACES_OBJECT_SHADERS_H

#include <unordered_map>
#include <vector>

#include <utils/bindings.h>
#include <utils/pipeline.h>
#include <utils/vertexLayout.h>

#include "object.h"

namespace moon::interfaces {

// How the objects of one kind are drawn: their shaders and what these take. An object is drawn in the passes it has
// shaders for. The names of the shaders are paths: absolute, or from the folder of the shaders of the pass.
// The sets a shader gets: 0 - the scene, 1 - of the pass, from 2 on - of the object. In the shadow pass: 0 - the
// light, from 1 on - of the object.
struct ObjectShaders {
    utils::ShaderNames drawing{};   // into the G-buffer: the fragment one writes it by writeGBuffer of deferredGraphics/shaders/base/gbuffer.glsl
    utils::ShaderNames shadow{};    // the fragment one is optional
    // Right to the light, after all the lights: seen where nothing is drawn, and it lights the air everywhere. The fragment one
    // writes it by writeLight of deferredGraphics/shaders/__methods__/lightOutput.glsl, the set 1 is the G-buffer.
    utils::ShaderNames sky{};
    utils::ShaderNames outlining{}; // into the G-buffer too, around what is drawn: for the property outlining
    // only the sides that face the light cast the shadow; otherwise either does
    bool shadowOfFrontSides{ false };

    // The sets of the object, in order. The first one is Object::getDescriptorSet, the rest the object binds itself as
    // it is rendered.
    std::vector<utils::Bindings> objectBindings{};
    uint32_t pushConstantSize{ 0 };

    utils::VertexLayout vertexLayout{};

    // of all the sets they take: those of the pass come before those of the object
    std::vector<utils::Bindings> allBindings(std::vector<utils::Bindings> passBindings) const;
};

// whether an outline is asked for and there are shaders for it
bool isOutlined(const Object& object);

// The pipelines a pass draws the objects with, of the kinds it has met.
using ObjectPipelines = std::unordered_map<const ObjectShaders*, utils::Pipeline>;

} // moon::interfaces

#endif // MOON_INTERFACES_OBJECT_SHADERS_H
