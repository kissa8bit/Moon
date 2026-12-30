#ifndef MOON_UTILS_BINDINGS_H
#define MOON_UTILS_BINDINGS_H

#include <cstdint>
#include <vector>

#include <vulkan.h>

namespace moon::utils {

class Texture;
namespace vkDefault { class Buffer; }

// One place of a set: what lies there and which shaders see it.
struct Binding {
    enum Type {
        uniformBuffer,
        storageBuffer,
        texture,            // an image read by a sampler
        writtenTexture,     // the same of an image that shaders write as well
        storageImage,       // read and written by pixels, without a sampler
        attachment,         // what the same render pass has drawn, read at the same pixel only
        depthAttachment
    };
    enum Stage : uint32_t {
        vertex = 1,
        fragment = 2,
        compute = 4
    };

    Type type;
    uint32_t stages;        // of Stage
    uint32_t count{ 1 };    // more than one - an array

    bool operator==(const Binding&) const = default;
};

// The places of a set, by their numbers in the shader.
using Bindings = std::vector<Binding>;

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
    ShaderResource(const vkDefault::Buffer& buffer);
    ShaderResource(const Texture& texture);
    ShaderResource(VkImageView view, VkSampler sampler);
    explicit ShaderResource(const std::vector<ShaderResource>& array);

    // of a layout that has such a binding at this number
    void write(VkDevice device, DescriptorSet descriptorSet, uint32_t number, const Binding& binding) const;
};

using ShaderResources = std::vector<ShaderResource>;

// the same as Vulkan takes them
VkDescriptorType descriptorType(Binding::Type type);
std::vector<VkDescriptorSetLayoutBinding> layoutBindings(const Bindings& bindings);

} // moon::utils

#endif // MOON_UTILS_BINDINGS_H
