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
    ShaderNames names;      // from the folder, or absolute paths; a pass that draws only the depth may go without the fragment one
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
    back,
    front
};

enum class Topology {
    triangles,
    lines
};

// What is drawn by the depth that is in its image.
enum class Depth {
    off,        // everything
    nearest,    // what is closer, and its depth takes the place of that one
    behind      // what is farther, the depth stays
};

// Moves the depth of what is drawn away, so that a surface does not cast a shadow on itself.
struct DepthBias {
    float constant{ 0.0f };
    float slope{ 0.0f };    // of the surface to the one who looks
};

// The marks of the pixels, they lie together with the depth.
enum class Stencil {
    off,
    mark,       // marks where it is
    unmarked    // is drawn only where there is no mark, and marks it
};

// What becomes of the colour which is in the image already.
enum class Blend {
    replace,    // the new one is instead of it
    keep,       // it stays, the new one is dropped
    add,        // the sum, of the alphas the greater one
    screen,     // as add, but the brighter it is the less is added
    multiply,   // it is dimmed by the new one, its alpha stays
    over        // the new one covers it by its alpha, that it is multiplied by
};
using Blends = std::vector<Blend>;      // of the images of the pass, in order

// All that a pipeline is made by, but the pass it draws in. It can be kept, copied and changed: the pipelines are made by it
// anew any time. What is not set is as simple as it can be: triangles without vertex buffers, seen from both sides
// and over everything.
class PipelineDescription {
private:
    Shaders shaders;
    Constants constants;
    SetLayouts setLayouts;
    PushConstants pushConstants;
    VertexLayout vertexLayout;
    Topology topology{ Topology::triangles };
    Cull cull{ Cull::none };
    Depth depth{ Depth::off };
    DepthBias depthBias;
    Stencil stencil{ Stencil::off };
    Blends blends;

    friend class Pipeline;

public:
    // Each takes the place of what was set before.
    PipelineDescription& set(const Shaders& value) { shaders = value; return *this; }
    PipelineDescription& set(const Constants& value) { constants = value; return *this; }
    PipelineDescription& set(const SetLayouts& value) { setLayouts = value; return *this; }
    PipelineDescription& set(const PushConstants& value) { pushConstants = value; return *this; }
    PipelineDescription& set(const VertexLayout& value) { vertexLayout = value; return *this; }
    PipelineDescription& set(Topology value) { topology = value; return *this; }
    PipelineDescription& set(Cull value) { cull = value; return *this; }
    PipelineDescription& set(Depth value) { depth = value; return *this; }
    PipelineDescription& set(const DepthBias& value) { depthBias = value; return *this; }
    PipelineDescription& set(Stencil value) { stencil = value; return *this; }
    PipelineDescription& set(const Blends& value) { blends = value; return *this; }
};

} // moon::utils

#endif // MOON_UTILS_PIPELINEDESCRIPTION_H
