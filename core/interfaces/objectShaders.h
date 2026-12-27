#ifndef MOON_INTERFACES_OBJECT_SHADERS_H
#define MOON_INTERFACES_OBJECT_SHADERS_H

#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan.h>

#include <utils/vkdefault.h>

#include "object.h"

namespace moon::interfaces {

enum class ShaderType
{
    Vertex,
    Fragment,
    Compute
};

using ShaderNames = std::unordered_map<ShaderType, std::string>;
// what makes the layouts of the sets of an object, in their order
using ObjectLayouts = std::vector<utils::vkDefault::DescriptorSetLayout (*)(VkDevice)>;

// How the objects of one kind are drawn: their shaders and what these take. An object is drawn in the passes it has
// shaders for. The names of the shaders are paths: absolute, or from the folder of the shaders of the pass.
// The sets a shader gets: 0 - the camera, 1 - of the pass, from 2 on - of the object. In the shadow pass: 0 - the
// light, from 1 on - of the object.
struct ObjectShaders {
    ShaderNames drawing{};  // into the G-buffer: the fragment one writes it by writeGBuffer of deferredGraphics/shaders/base/gbuffer.glsl
    ShaderNames shadow{};   // the fragment one is optional

    // The sets of the object, in order. The first one is Object::getDescriptorSet, the rest the object binds itself as
    // it is rendered.
    ObjectLayouts objectLayouts{};
    uint32_t pushConstantSize{ 0 };

    // of the vertex buffers, none - the vertex shader makes the vertices by their numbers
    std::vector<VkVertexInputBindingDescription> vertexBindings{};
    std::vector<VkVertexInputAttributeDescription> vertexAttributes{};

    // points into the vectors above
    VkPipelineVertexInputStateCreateInfo vertexInput() const;
    // the sets of the pass come before those of the object
    utils::vkDefault::PipelineLayout createPipelineLayout(VkDevice device, std::vector<VkDescriptorSetLayout> passLayouts) const;
};

struct PipelineDesc {
    utils::vkDefault::PipelineLayout pipelineLayout;
    utils::vkDefault::Pipeline pipeline;
};

// The pipelines a pass draws the objects with: the engine's own ones by the type of the object, those of the custom
// objects by their shaders.
struct ObjectPipelines {
    std::unordered_map<ObjectType, PipelineDesc, ObjectType::Hasher> types;
    std::unordered_map<const ObjectShaders*, PipelineDesc> customs;

    // null - the pass does not draw such objects
    const PipelineDesc* find(const Object& object) const;
};

} // moon::interfaces

#endif // MOON_INTERFACES_OBJECT_SHADERS_H
