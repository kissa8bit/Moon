#ifndef MOON_UTILS_MEMORY_H
#define MOON_UTILS_MEMORY_H

#include <vulkan.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

namespace moon::utils {

// The piece of memory an image lives in.
struct MemoryRoom {
    VkDeviceMemory memory{ VK_NULL_HANDLE };
    VkDeviceSize offset{ 0 };
    VkDeviceSize size{ 0 };
    uint32_t type{ 0 };
};

// The rooms of the images nobody reads any more in the frame: others are made in them. The first of such writes spoils what
// was there, so it waits for the last reading, and the new images begin from scratch.
class SpareMemory {
private:
    std::vector<MemoryRoom> rooms;

public:
    void add(const MemoryRoom& room);
    // none if it fits in no room
    std::optional<MemoryRoom> take(const VkMemoryRequirements& requirements, uint32_t type);
};

class Memory {
private:
    struct Description {
        uint64_t alignment{ 0 };
        uint64_t size{ 0 };
        std::string name{};
        bool shared{ false };
    };

    uint64_t totalMemoryUsed{ 0 };
    std::unordered_map<VkDeviceMemory, Description> memoryMap;
    std::mutex mtx;

    // One allocation cut into equal slots, for small buffers.
    struct BlockKey {
        VkDevice device{ VK_NULL_HANDLE };
        uint32_t memoryType{ 0 };
        VkDeviceSize slot{ 0 };
        bool operator<(const BlockKey& other) const;
    };
    struct Block {
        BlockKey key;
        VkDeviceMemory memory{ VK_NULL_HANDLE };
        void* mapped{ nullptr };
        std::vector<uint32_t> freeSlots;
        uint32_t used{ 0 };
    };
    std::map<BlockKey, std::vector<std::unique_ptr<Block>>> blocks;
    std::unordered_map<VkDeviceMemory, Block*> blockOf;
    std::mutex blocksMtx;

    Memory() = default;
    ~Memory();
public:

    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    static Memory& instance();

    VkResult allocate(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkMemoryRequirements requirements,
        VkMemoryPropertyFlags properties,
        VkDeviceMemory* memory,
        const std::string& name = "");

    void nameMemory(
        VkDeviceMemory memory,
        const std::string& name);

    void free(
        VkDeviceMemory memory);

    // Phones allow only about 4096 allocations in all (maxMemoryAllocationCount),
    // and every object holds a few small uniform buffers. Buffers up to sliceLimit
    // take a slot of a shared block instead of an allocation of their own.
    struct Slice {
        VkDeviceMemory memory{ VK_NULL_HANDLE };
        VkDeviceSize offset{ 0 };
        void* mapped{ nullptr };
    };
    static constexpr VkDeviceSize sliceLimit = 64 * 1024;

    VkResult allocateSlice(
        VkPhysicalDevice physicalDevice,
        VkDevice device,
        VkMemoryRequirements requirements,
        VkMemoryPropertyFlags properties,
        Slice* slice);

    void freeSlice(
        VkDevice device,
        const Slice& slice);

    void status();
};

}

#endif // MOON_UTILS_MEMORY_H