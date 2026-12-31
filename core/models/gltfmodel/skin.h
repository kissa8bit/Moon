#ifndef MOON_MODELS_GLTFMODEL_SKIN_H
#define MOON_MODELS_GLTFMODEL_SKIN_H

#include <vector>

#include <math/linearAlgebra.h>

namespace moon::models {

struct Joint {
    uint32_t node{ 0 };             // its place in the list
    math::mat4 inverseBindMatrix{ math::mat4::identity() };
};

using Skin = std::vector<Joint>;
using Skins = std::vector<Skin>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_SKIN_H
