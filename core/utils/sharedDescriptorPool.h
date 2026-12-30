#ifndef MOON_UTILS_SHAREDDESCRIPTORPOOL_H
#define MOON_UTILS_SHAREDDESCRIPTORPOOL_H

#include <cstdint>
#include <list>
#include <vector>

#include "commandBuffer.h"
#include "vkdefault.h"

namespace moon::utils {

enum class DescriptorPoolType {
    Objects,
    Lights,
    Cameras,
    Mediums,
    Models,
    DepthMaps
};

// One pool for many owners of the same kind, taken from the device: device.descriptorPool(type).
// A driver rounds every VkDescriptorPool up (64 KB on NVIDIA), too much for the couple of sets an object needs.
// The pool grows by blocks and lives as long as the device, so everything taken from it must go before the device.
class SharedDescriptorPool {
private:
    // Owners with the same bindings and number of sets: any of them can take the place another one left.
    struct Kind {
        uint32_t setsPerOwner{ 0 };
        vkDefault::DescriptorSetLayout layout;
        std::vector<vkDefault::DescriptorPool> blocks;
        std::vector<DescriptorSets> free;
    };

    VkDevice device{ VK_NULL_HANDLE };
    uint32_t ownersPerBlock{ 0 };
    std::list<Kind> kinds; // a list, the taken sets point at their kind

    Kind& kindOf(const Bindings& bindings, uint32_t setsPerOwner);
    void addBlock(Kind& kind);

public:
    // The sets of one owner: one for each frame, or one for them all. They go back to the pool with it.
    class Sets {
    private:
        DescriptorSets sets;
        Kind* kind{ nullptr };

    public:
        Sets() = default;
        Sets(DescriptorSets sets, Kind* kind);
        ~Sets();
        Sets(const Sets&) = delete;
        Sets& operator=(const Sets&) = delete;
        Sets(Sets&& other) noexcept;
        Sets& operator=(Sets&& other) noexcept;

        const DescriptorSet& at(const FrameCommandBuffer& commandBuffer) const;
        void write(uint32_t frame, const ShaderResources& resources, uint32_t firstBinding = 0) const;
    };

    SharedDescriptorPool(VkDevice device, uint32_t ownersPerBlock);
    SharedDescriptorPool(const SharedDescriptorPool&) = delete;
    SharedDescriptorPool& operator=(const SharedDescriptorPool&) = delete;

    // The sets may have been written by an owner before, so all their bindings are to be written anew.
    Sets allocate(const Bindings& bindings, uint32_t setsPerOwner);
    // one for all the frames, with what lies in it
    Sets allocateOne(const Bindings& bindings, const ShaderResources& resources);
};

}
#endif // MOON_UTILS_SHAREDDESCRIPTORPOOL_H
