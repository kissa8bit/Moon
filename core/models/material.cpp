#include "material.h"

namespace moon::models {

Material::Material(const utils::Texture* emptyTexture) {
    baseColor = emptyTexture;
    metallicRoughness = emptyTexture;
    normal = emptyTexture;
    occlusion = emptyTexture;
    emissive = emptyTexture;
    extensions.specularGlossiness = emptyTexture;
    extensions.diffuse = emptyTexture;
}

utils::ShaderResources Material::textures() const {
    const bool metallic = pbrWorkflows == PbrWorkflow::METALLIC_ROUGHNESS;
    return {
        *(metallic ? baseColor : extensions.diffuse).texture,
        *(metallic ? metallicRoughness : extensions.specularGlossiness).texture,
        *normal.texture,
        *occlusion.texture,
        *emissive.texture
    };
}

Material::Buffer::Buffer(const Material& material, uint32_t primitive) 
    : primitive(primitive) 
{
    emissiveFactor = material.emissive.factor;
    colorTextureSet = material.baseColor.coordSet;
    normalTextureSet = material.normal.coordSet;
    occlusionTextureSet = material.occlusion.coordSet;
    emissiveTextureSet = material.emissive.coordSet;
    alphaMask = static_cast<float>(material.alphaMode);
    alphaMaskCutoff = material.alphaCutoff;
    doubleSided = material.doubleSided ? 1.0f : 0.0f;
    workflow = static_cast<float>(material.pbrWorkflows);

    switch (material.pbrWorkflows)
    {
        case Material::PbrWorkflow::METALLIC_ROUGHNESS: {
            baseColorFactor = material.baseColor.factor;
            metallicFactor = material.metallicRoughness.factor[Material::metallicIndex];
            roughnessFactor = material.metallicRoughness.factor[Material::roughnessIndex];
            physicalDescriptorTextureSet = material.metallicRoughness.coordSet;
            break;
        }
        case Material::PbrWorkflow::SPECULAR_GLOSSINESS: {
            physicalDescriptorTextureSet = material.extensions.specularGlossiness.coordSet;
            diffuseFactor = material.extensions.diffuse.factor;
            specularFactor = material.extensions.specularGlossiness.factor;
            break;
        }
    }
}

Material::Buffer Material::buffer(uint32_t primitive) const {
    return Buffer(*this, primitive);
}

} // moon::models
