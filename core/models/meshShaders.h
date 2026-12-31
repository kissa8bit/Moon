#ifndef MOON_MODELS_MESH_SHADERS_H
#define MOON_MODELS_MESH_SHADERS_H

#include <string>

#include <interfaces/objectShaders.h>

namespace moon::models {

// How the meshes are drawn, see interfaces::Model::shaders. The vertex shaders are made for each layout of the vertices,
// kind is the ending of their names: shaders/base/base<kind>.vert and so on.
interfaces::ObjectShaders meshShaders(const std::string& kind, const utils::VertexLayout& vertexLayout);

} // moon::models

#endif // MOON_MODELS_MESH_SHADERS_H
