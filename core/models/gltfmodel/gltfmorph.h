#ifndef MOON_MODELS_GLTFMODEL_MORPH_H
#define MOON_MODELS_GLTFMODEL_MORPH_H

#include <algorithm>
#include <string>
#include <vector>

#include <utils/memory.h>

#include <interfaces/model.h>

namespace moon::models {

struct GltfMorphWeight : public interfaces::MorphWeights {
    GltfMorphWeight(const utils::PhysicalDevice& device, size_t morphTargetCount) {
        const size_t bufferSize = sizeof(uint32_t) * 4 + sizeof(float) * morphTargetCount;
        deviceBuffer = utils::Buffer(device, bufferSize, utils::Buffer::uniform, utils::Buffer::Place::host);
        moon::utils::Memory::instance().nameMemory(deviceBuffer,
            std::string(__FILE__) + " in line " + std::to_string(__LINE__) + ", GltfMorphWeight::GltfMorphWeight, deviceBuffer");
        hostBuffer.count = std::min(static_cast<uint32_t>(morphTargetCount), maxTargets);
    }

    void update(const std::vector<float>& weights) {
        std::copy_n(weights.begin(), std::min<size_t>(weights.size(), hostBuffer.count), hostBuffer.weights);
        deviceBuffer.copy(&hostBuffer);
    }
};

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_MORPH_H
