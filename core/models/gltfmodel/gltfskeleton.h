#ifndef MOON_MODELS_GLTFSKELETON_H
#define MOON_MODELS_GLTFSKELETON_H

#include <string>

#include <utils/memory.h>

#include <interfaces/model.h>

#include "skin.h"

namespace moon::models {

struct GltfSkeleton : public interfaces::Skeleton {
    GltfSkeleton(const utils::PhysicalDevice& device, size_t jointCount) {
        const size_t bufferSize = sizeof(math::mat4) * (jointCount + 1);
        deviceBuffer = utils::Buffer(device, bufferSize, utils::Buffer::uniform, utils::Buffer::Place::host);
        moon::utils::Memory::instance().nameMemory(deviceBuffer, std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", GltfSkeleton::GltfSkeleton, deviceBuffer");
    }

    void update(const math::mat4& matrix) {
        hostBuffer.matrix = transpose(matrix);
        deviceBuffer.copy(&hostBuffer);
    }

    // a mesh with a skin stands where its joints are, its own node does not move it
    void update(const Skin& skin, const std::vector<math::mat4>& matrices) {
        for (size_t i = 0; i < skin.size(); i++) {
            hostBuffer.jointMatrix[i] = transpose(matrices.at(skin[i].node) * skin[i].inverseBindMatrix);
        }
        deviceBuffer.copy(&hostBuffer);
    }
};

} // moon::models

#endif // MOON_MODELS_GLTFSKELETON_H
