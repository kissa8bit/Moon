#include "memory.h"

#include "operations.h"

#include <iostream>
#include <iomanip>
#include <algorithm>

namespace moon::utils {

void SpareMemory::add(const MemoryRoom& room) {
    rooms.push_back(room);
}

std::optional<MemoryRoom> SpareMemory::take(const VkMemoryRequirements& requirements, uint32_t type) {
    for (auto& room : rooms) {
        const VkDeviceSize offset = (room.offset + requirements.alignment - 1) / requirements.alignment * requirements.alignment;
        const VkDeviceSize end = room.offset + room.size;
        if (room.type != type || offset + requirements.size > end) continue;

        const MemoryRoom taken{ room.memory, offset, requirements.size, type };
        room.offset = offset + requirements.size;
        room.size = end - room.offset;
        return taken;
    }
    return std::nullopt;
}

Memory::~Memory() {
#ifndef DEBUG_PRINT_DISABLE
    status();
#endif
};

Memory& Memory::instance() {
    static Memory s;
    return s;
}

VkResult Memory::allocate(VkPhysicalDevice physicalDevice, VkDevice device, VkMemoryRequirements requirements, VkMemoryPropertyFlags properties, VkDeviceMemory* memory, const std::string& name) {
    VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = physicalDevice::findMemoryTypeIndex(physicalDevice, requirements.memoryTypeBits, properties);
    const VkResult result = CHECK(vkAllocateMemory(device, &allocInfo, nullptr, memory));
    if (result == VK_SUCCESS) {
        uint64_t align = requirements.alignment ? requirements.alignment : 1u;
        uint64_t requested = requirements.size;
        uint64_t allocated = ((requested + align - 1) / align) * align;

        std::lock_guard<std::mutex> lock(mtx);
        memoryMap[*memory] = Description{ align, allocated, name };
        totalMemoryUsed += allocated;
    }

    return result;
}

void Memory::nameMemory(VkDeviceMemory memory, const std::string& name) {
    std::lock_guard<std::mutex> lock(mtx);
    if (auto memIt = memoryMap.find(memory); memIt != memoryMap.end()) {
        auto& desc = memIt->second;
        if (!desc.shared) desc.name = name;
    }
}

bool Memory::BlockKey::operator<(const BlockKey& other) const {
    if (device != other.device) return device < other.device;
    if (memoryType != other.memoryType) return memoryType < other.memoryType;
    return slot < other.slot;
}

VkResult Memory::allocateSlice(VkPhysicalDevice physicalDevice, VkDevice device, VkMemoryRequirements requirements, VkMemoryPropertyFlags properties, Slice* slice) {
    // Power-of-two slots: every slot offset keeps the buffer's alignment.
    VkDeviceSize slot = 256;
    while (slot < requirements.size || slot < requirements.alignment) slot <<= 1;
    const BlockKey key{ device, physicalDevice::findMemoryTypeIndex(physicalDevice, requirements.memoryTypeBits, properties), slot };

    std::lock_guard<std::mutex> lock(blocksMtx);
    auto& list = blocks[key];
    Block* block = nullptr;
    for (auto& candidate : list) {
        if (!candidate->freeSlots.empty()) {
            block = candidate.get();
            break;
        }
    }
    if (!block) {
        const VkDeviceSize blockSize = std::max<VkDeviceSize>(VkDeviceSize(1) << 20, slot * 16);
        VkMemoryRequirements blockRequirements = requirements;
        blockRequirements.size = blockSize;
        blockRequirements.alignment = slot;

        auto created = std::make_unique<Block>();
        created->key = key;
        if (const VkResult result = allocate(physicalDevice, device, blockRequirements, properties, &created->memory, "shared block of " + std::to_string(slot) + " byte slots"); result != VK_SUCCESS) {
            return result;
        }
        {
            std::lock_guard<std::mutex> mapLock(mtx);
            memoryMap[created->memory].shared = true;
        }
        if (properties & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            CHECK(vkMapMemory(device, created->memory, 0, VK_WHOLE_SIZE, 0, &created->mapped));
        }
        const uint32_t count = static_cast<uint32_t>(blockSize / slot);
        created->freeSlots.reserve(count);
        for (uint32_t i = count; i > 0; i--) created->freeSlots.push_back(i - 1);

        block = created.get();
        blockOf[block->memory] = block;
        list.push_back(std::move(created));
    }

    const uint32_t index = block->freeSlots.back();
    block->freeSlots.pop_back();
    block->used++;

    slice->memory = block->memory;
    slice->offset = VkDeviceSize(index) * slot;
    slice->mapped = block->mapped ? static_cast<uint8_t*>(block->mapped) + slice->offset : nullptr;
    return VK_SUCCESS;
}

void Memory::freeSlice(VkDevice device, const Slice& slice) {
    std::lock_guard<std::mutex> lock(blocksMtx);
    const auto it = blockOf.find(slice.memory);
    if (it == blockOf.end()) return;

    Block* block = it->second;
    block->freeSlots.push_back(static_cast<uint32_t>(slice.offset / block->key.slot));
    if (--block->used > 0) return;

    // Last slot gone: give the block back, so nothing outlives the device.
    if (block->mapped) vkUnmapMemory(device, block->memory);
    free(block->memory);
    vkFreeMemory(device, block->memory, nullptr);
    blockOf.erase(it);
    auto& list = blocks[block->key];
    list.erase(std::find_if(list.begin(), list.end(), [block](const auto& candidate) { return candidate.get() == block; }));
}

void Memory::free(VkDeviceMemory memory) {
    std::lock_guard<std::mutex> lock(mtx);
    if (auto memIt = memoryMap.find(memory); memIt != memoryMap.end()) {
        const auto& desc = memIt->second;
        totalMemoryUsed -= desc.size;
        memoryMap.erase(memory);
    }
}

void Memory::status() {
    std::lock_guard<std::mutex> lock(mtx);
    for (const auto& [memory, desc] : memoryMap) {
        std::cout << std::setw(16) << (uint64_t)memory << "\t"
                  << std::setw(16) << desc.alignment << "\t"
                  << std::setw(16) << desc.size << "\t"
                  << std::setw(16) << desc.name << std::endl;
    }

    std::cout << "Total allocations : " << memoryMap.size() << std::endl;
    std::cout << "Total memory used : " << totalMemoryUsed << std::endl;
}

}