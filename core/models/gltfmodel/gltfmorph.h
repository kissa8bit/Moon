#ifndef MOON_MODELS_GLTFMODEL_MORPH_H
#define MOON_MODELS_GLTFMODEL_MORPH_H

#include <unordered_map>

#include <utils/memory.h>

#include <interfaces/model.h>

#include "node.h"

namespace moon::models {

struct GltfMorphWeight : public interfaces::MorphWeights {
    GltfMorphWeight() = default;
    GltfMorphWeight(const utils::PhysicalDevice& device, uint32_t morphTargetCount) {
        const size_t bufferSize = sizeof(uint32_t) * 4 + sizeof(float) * morphTargetCount;
        deviceBuffer = utils::Buffer(device, bufferSize, utils::Buffer::uniform, utils::Buffer::Place::host);
        moon::utils::Memory::instance().nameMemory(deviceBuffer,
            std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", GltfMorphWeight::GltfMorphWeight, deviceBuffer");
        hostBuffer.count = morphTargetCount;
    }

    void update(const Node& node) {
        const uint32_t count = std::min(static_cast<uint32_t>(node.weights.size()), maxTargets);
        hostBuffer.count = count;
        for (uint32_t i = 0; i < count; i++) {
            hostBuffer.weights[i] = node.weights[i];
        }
        deviceBuffer.copy(&hostBuffer);
    }
};


} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MORPH_H
