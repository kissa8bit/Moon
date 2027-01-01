#include "buffer.h"

#include "memory.h"
#include "operations.h"

#include <cstring>
#include <utility>

namespace moon::utils {

namespace {

VkBufferUsageFlags vulkanOf(uint32_t usage) {
    VkBufferUsageFlags flags = 0;
    if (usage & Buffer::vertices) flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (usage & Buffer::indices) flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (usage & Buffer::uniform) flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & Buffer::storage) flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & Buffer::indirect) flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (usage & Buffer::copySource) flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (usage & Buffer::copyTarget) flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    return flags;
}

VkMemoryPropertyFlags vulkanOf(Buffer::Place place) {
    constexpr VkMemoryPropertyFlags device = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    switch (place) {
        case Buffer::Place::host: return host;
        case Buffer::Place::device: return device;
        case Buffer::Place::shared: return device | host;
    }
    return host;
}

}

void Buffer::swap(Buffer& other) noexcept {
    std::swap(device, other.device);
    std::swap(descriptor, other.descriptor);
    std::swap(memory, other.memory);
    std::swap(memoryOffset, other.memoryOffset);
    std::swap(sliced, other.sliced);
    std::swap(mapped, other.mapped);
    std::swap(bytes, other.bytes);
}

Buffer::Buffer(Buffer&& other) noexcept {
    swap(other);
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    swap(other);
    return *this;
}

Buffer::Buffer(const PhysicalDevice& physicalDevice, size_t size, uint32_t usage, Place place, const std::string& name)
    : device(physicalDevice.device()), bytes(size)
{
    VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = vulkanOf(usage);
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK(vkCreateBuffer(device, &bufferInfo, nullptr, &descriptor));

    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, descriptor, &requirements);
    const VkMemoryPropertyFlags properties = vulkanOf(place);

    sliced = requirements.size <= Memory::sliceLimit;
    if (sliced) {
        Memory::Slice slice;
        CHECK(Memory::instance().allocateSlice(physicalDevice, device, requirements, properties, &slice));
        memory = slice.memory;
        memoryOffset = slice.offset;
        mapped = slice.mapped;
    } else {
        CHECK(Memory::instance().allocate(physicalDevice, device, requirements, properties, &memory, name));
        if (place != Place::device) CHECK(vkMapMemory(device, memory, 0, size, 0, &mapped));
    }
    CHECK(vkBindBufferMemory(device, descriptor, memory, memoryOffset));
}

Buffer::~Buffer() {
    if (descriptor) vkDestroyBuffer(device, descriptor, nullptr);
    if (!memory) return;

    if (sliced) {
        Memory::instance().freeSlice(device, Memory::Slice{ memory, memoryOffset, nullptr });
    } else {
        Memory::instance().free(memory);
        vkFreeMemory(device, memory, nullptr);
    }
}

void Buffer::copy(const void* data) {
    copy(data, 0, bytes);
}

void Buffer::copy(const void* data, size_t offset, size_t size) {
    if (size == 0) return;
    CHECK_M(mapped != nullptr, std::string("[ Buffer::copy ] the host does not see the buffer"));
    CHECK_M(offset + size <= bytes, std::string("[ Buffer::copy ] out of bounds"));
    std::memcpy(static_cast<uint8_t*>(mapped) + offset, data, size);
}

void Buffer::read(void* data) const {
    CHECK_M(mapped != nullptr, std::string("[ Buffer::read ] the host does not see the buffer"));
    std::memcpy(data, mapped, bytes);
}

size_t Buffer::size() const {
    return bytes;
}

Buffer::operator const VkBuffer&() const {
    return descriptor;
}

Buffer createDeviceBuffer(const PhysicalDevice& device, const CommandBuffer& commandBuffer, const void* data, size_t size, uint32_t usage, Buffer& cache) {
    cache = Buffer(device, size, Buffer::copySource, Buffer::Place::host, "createDeviceBuffer, cache");
    cache.copy(data);

    Buffer buffer(device, size, usage | Buffer::copyTarget, Buffer::Place::device, "createDeviceBuffer, device");
    commandBuffer.copy(cache, buffer);
    return buffer;
}

UniformBuffer::UniformBuffer(const PhysicalDevice& physicalDevice, uint32_t imageCount, size_t size) : outdated(imageCount, true) {
    for (uint32_t i = 0; i < imageCount; i++) {
        cache.emplace_back(physicalDevice, size, Buffer::copySource, Buffer::Place::host, "UniformBuffer, cache " + std::to_string(i));
        device.emplace_back(physicalDevice, size, Buffer::uniform | Buffer::storage | Buffer::copyTarget, Buffer::Place::device, "UniformBuffer, device " + std::to_string(i));
    }
}

void UniformBuffer::raiseFlags() {
    outdated.assign(outdated.size(), true);
}

void UniformBuffer::update(const FrameCommandBuffer& commandBuffer, const void* data) {
    const auto index = commandBuffer.resourceIndex().get();
    if (index >= device.size() || !outdated[index]) return;

    outdated[index] = false;
    cache[index].copy(data);
    commandBuffer.copy(cache[index], device[index]);
}

}
