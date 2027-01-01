#ifndef MOON_UTILS_PIPELINEDESCRIPTION_H
#define MOON_UTILS_PIPELINEDESCRIPTION_H

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "bindings.h"
#include "vertexLayout.h"

namespace moon::utils {

enum class ShaderType
{
    Vertex,
    Fragment,
    Compute
};

using ShaderNames = std::unordered_map<ShaderType, std::string>;

// The settings of a pipeline, each of its own type: PipelineDescription::set tells them by it.

struct Shaders {
    std::filesystem::path folder;
    ShaderNames names;      // from the folder, or absolute paths
};

// The values of the specialization constants of the fragment shader by their numbers.
using Constants = std::map<uint32_t, uint32_t>;

// What lies in the sets the shaders read, from the set 0 on.
using SetLayouts = std::vector<Bindings>;

// What Pipeline::pushConstants gives to all the shaders.
struct PushConstants {
    uint32_t size{ 0 };     // bytes
};

// Which sides of the triangles are not drawn. The corners of the front one go counter-clockwise.
enum class Cull {
    none,
    back
};

// What becomes of the colour which is in the image already.
enum class Blend {
    replace,    // the new one is instead of it
    over        // the new one covers it by its alpha, that it is multiplied by
};
using Blends = std::vector<Blend>;      // of the images of the pass, in order

// All that a pipeline is made by, but the pass it draws in. It can be kept, copied and changed: the pipelines are made by it
// anew any time. What is not set is as simple as it can be: triangles without vertex buffers, seen from both sides.
class PipelineDescription {
private:
    Shaders shaders;
    Constants constants;
    SetLayouts setLayouts;
    PushConstants pushConstants;
    VertexLayout vertexLayout;
    Cull cull{ Cull::none };
    Blends blends;

    friend class Pipeline;

public:
    // Each takes the place of what was set before.
    PipelineDescription& set(const Shaders& value) { shaders = value; return *this; }
    PipelineDescription& set(const Constants& value) { constants = value; return *this; }
    PipelineDescription& set(const SetLayouts& value) { setLayouts = value; return *this; }
    PipelineDescription& set(const PushConstants& value) { pushConstants = value; return *this; }
    PipelineDescription& set(const VertexLayout& value) { vertexLayout = value; return *this; }
    PipelineDescription& set(Cull value) { cull = value; return *this; }
    PipelineDescription& set(const Blends& value) { blends = value; return *this; }
};

} // moon::utils

#endif // MOON_UTILS_PIPELINEDESCRIPTION_H
