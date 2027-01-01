#ifndef MOON_MODELS_MESH_SHADERS_H
#define MOON_MODELS_MESH_SHADERS_H

#include <string>

#include <interfaces/objectShaders.h>

namespace moon::models {

// How the meshes are drawn, see interfaces::Model::shaders. Each kind of models has vertex shaders of its own, for the layout
// of its vertices: shaders/{deferred,outlining,shadow}/<kind>.vert; the fragment ones are common.
interfaces::ObjectShaders meshShaders(const std::string& kind, const utils::VertexLayout& vertexLayout);

} // moon::models

#endif // MOON_MODELS_MESH_SHADERS_H
