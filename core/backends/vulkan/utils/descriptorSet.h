#ifndef MOON_UTILS_DESCRIPTORSET_H
#define MOON_UTILS_DESCRIPTORSET_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

#include <utils/bindings.h>

namespace moon::utils {

class Texture;
class Buffer;

// A set the shaders read, taken from a pool; it is bound by Pipeline::bindDescriptorSets.
class DescriptorSet {
private:
    VkDescriptorSet descriptor{ VK_NULL_HANDLE };

public:
    DescriptorSet() = default;
    DescriptorSet(VkDescriptorSet descriptor) : descriptor(descriptor) {}
    operator VkDescriptorSet() const { return descriptor; }
};

using DescriptorSets = std::vector<DescriptorSet>;

// What a set gives the shader at one of its bindings: a buffer, an image or an array of images.
class ShaderResource {
private:
    VkBuffer buffer{ VK_NULL_HANDLE };
    struct Image {
        VkImageView view;
        VkSampler sampler;
    };
    std::vector<Image> images;

public:
    // an image that is not there
    ShaderResource();
    ShaderResource(const Buffer& buffer);
    ShaderResource(const Texture& texture);
    ShaderResource(VkImageView view, VkSampler sampler);
    explicit ShaderResource(const std::vector<ShaderResource>& array);

    // of a layout that has such a binding at this number
    void write(VkDevice device, DescriptorSet descriptorSet, uint32_t number, const Binding& binding) const;
};

using ShaderResources = std::vector<ShaderResource>;

// the bindings as Vulkan takes them
VkDescriptorType descriptorType(Binding::Type type);
std::vector<VkDescriptorSetLayoutBinding> layoutBindings(const Bindings& bindings);

} // moon::utils

#endif // MOON_UTILS_DESCRIPTORSET_H
