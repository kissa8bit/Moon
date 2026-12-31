#ifndef MOON_MODELS_MATERIAL_H
#define MOON_MODELS_MATERIAL_H

#include <vector>

#include <math/linearAlgebra.h>

#include <utils/bindings.h>
#include <utils/texture.h>

namespace moon::models {

struct Material {
    struct Buffer {
        math::vec4  baseColorFactor{ 0.0f };
        math::vec4  emissiveFactor{ 0.0f };
        math::vec4  diffuseFactor{ 0.0f };
        math::vec4  specularFactor{ 0.0f };
        float       workflow{ 0.0f };
        int         colorTextureSet{ -1 };
        int         physicalDescriptorTextureSet{ -1 };
        int         normalTextureSet{ -1 };
        int         occlusionTextureSet{ -1 };
        int         emissiveTextureSet{ -1 };
        float       metallicFactor{ 0.0f };
        float       roughnessFactor{ 0.0f };
        float       alphaMask{ 0.0f };
        float       alphaMaskCutoff{ 0.0f };
        float       doubleSided{ 0.0f };
		uint32_t    primitive{ 0 };     // its number, see Model::render

        Buffer(const Material& material, uint32_t primitive);
    };

    enum AlphaMode{ ALPHAMODE_OPAQUE, ALPHAMODE_MASK, ALPHAMODE_BLEND };
    enum PbrWorkflow { METALLIC_ROUGHNESS, SPECULAR_GLOSSINESS };

    static constexpr uint32_t metallicIndex = 0;
    static constexpr uint32_t roughnessIndex = 1;

    struct TextureParameters {
        const utils::Texture* texture{ nullptr };
        math::vec4 factor{ 1.0f };
        int8_t coordSet{ -1 };

        TextureParameters() = default;
        TextureParameters(const utils::Texture* texture) : texture(texture) {}
    };

    AlphaMode alphaMode = ALPHAMODE_OPAQUE;
    PbrWorkflow pbrWorkflows = METALLIC_ROUGHNESS;

    TextureParameters baseColor;
    TextureParameters metallicRoughness;
    TextureParameters normal;
    TextureParameters occlusion;
    TextureParameters emissive;
    struct {
        TextureParameters specularGlossiness;
        TextureParameters diffuse;
    } extensions;

    float alphaCutoff{1.0f};
    bool doubleSided{false};

    Material() = default;
    Material(const utils::Texture* empty);
    Buffer buffer(uint32_t primitive) const;
    utils::ShaderResources textures() const;    // five of them, in the order the shaders have them
};

using Materials = std::vector<Material>;

} // moon::models

#endif // MOON_MODELS_MATERIAL_H
