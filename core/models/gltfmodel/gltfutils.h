#ifndef MOON_MODELS_GLTFMODEL_UTILS_H
#define MOON_MODELS_GLTFMODEL_UTILS_H

#include <vector>

#include <math/linearAlgebra.h>

#include <utils/texture.h>

#include "tinyGLTF.h"

namespace moon::models {

template <typename T1, uint32_t n, typename T2>
void convert(math::Vector<T1, n>& dst,const std::vector<T2>& src) {
    if (src.size() == n) {
        for (size_t i = 0; i < n; ++i) {
            dst[static_cast<uint32_t>(i)] = static_cast<T1>(src[i]);
        }
    }
}

inline std::vector<float> toFloats(const std::vector<double>& src) {
    std::vector<float> dst;
    for (const double value : src) dst.push_back(static_cast<float>(value));
    return dst;
}

template <typename T>
math::vec3 toVector3f(const std::vector<T>& src) {
    math::vec3 dst;
    convert(dst, src);
    return dst;
}

template <typename T1, typename T2>
void convert(math::Quaternion<T1>& dst, const std::vector<T2>& src) {
    if (src.size() == 4) {
        dst = moon::math::Quaternion<T1>(
            static_cast<T1>(src[3]), static_cast<T1>(src[0]), static_cast<T1>(src[1]), static_cast<T1>(src[2])
        );
    }
}

template <typename T1, uint32_t n, uint32_t m, typename T2>
void convert(math::Matrix<T1, n, m>& dst, const std::vector<T2>& src) {
    if (src.size() == n * m) {
        const T2* data = src.data();
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                dst[static_cast<uint32_t>(i)][static_cast<uint32_t>(j)] = static_cast<T1>(data[m * i + j]);
            }
        }
    }
    dst = transpose(dst);
}

inline utils::TextureSampler::AddressMode addressModeOf(int32_t wrapMode) {
    using AddressMode = utils::TextureSampler::AddressMode;
    switch (wrapMode) {
    case 10497:
        return AddressMode::repeat;
    case 33071:
        return AddressMode::clampToEdge;
    case 33648:
        return AddressMode::mirroredRepeat;
    };
    return AddressMode::repeat;
}

inline utils::TextureSampler::Filter filterOf(int32_t filterMode) {
    using Filter = utils::TextureSampler::Filter;
    switch (filterMode) {
    case 9728:
    case 9984:
    case 9985:
        return Filter::nearest;
    case 9729:
    case 9986:
    case 9987:
        return Filter::linear;
    }
    return Filter::linear;
}

template<typename Type = const void*>
struct GltfBufferExtractor {
    Type data{ nullptr };
    size_t count{0};
    int componentType{ tinygltf::invalidIndex };
    int type{ tinygltf::invalidIndex };

    GltfBufferExtractor(const tinygltf::Model& gltfModel, const int accessorsIndex) {
        const auto& accessor = gltfModel.accessors.at(accessorsIndex);
        const auto& bufferView = gltfModel.bufferViews.at(accessor.bufferView);
        const auto& buffer = gltfModel.buffers.at(bufferView.buffer);
        data = (Type)&buffer.data[accessor.byteOffset + bufferView.byteOffset];
        count = accessor.count;
        componentType = accessor.componentType;
        type = accessor.type;
    }
};

inline bool isValid(const int index) {
    return index != tinygltf::invalidIndex;
}

inline bool isInvalid(const int index) {
    return !isValid(index);
}

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_UTILS_H