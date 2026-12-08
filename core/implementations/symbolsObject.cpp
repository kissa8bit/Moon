#include "symbolsObject.h"

#include <utils/operations.h>

#include "baseObject.h"

namespace moon::implementations {

SymbolsObject::SymbolsObject()
    :   interfaces::Object(interfaces::ObjectMask(interfaces::ObjectType::symbols, interfaces::ObjectProperty::enable)),
        uniformBuffer(&hostBuffer, sizeof(hostBuffer))
{
    hostBuffer.modelMatrix = math::mat4::identity();
}

void SymbolsObject::update(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) {
    uniformBuffer.update(resourceIndex, commandBuffer);
}

void SymbolsObject::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    // one uniform buffer, as for a BaseObject
    descriptorSetLayout = BaseObject::createDescriptorSetLayout(device.device());
    descriptorPool = utils::vkDefault::DescriptorPool(device.device(), { &descriptorSetLayout }, imageCount);
    descriptors = descriptorPool.allocateDescriptorSets(descriptorSetLayout, imageCount);
    for (size_t i = 0; i < imageCount; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptors.at(i), uniformBuffer.device.at(i).descriptorBufferInfo());
        utils::descriptorSet::update(device.device(), writes);
    }
}

void SymbolsObject::create(const utils::PhysicalDevice& device, VkCommandPool, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);
    createDescriptors(device, imageCount);
}

utils::Buffers& SymbolsObject::buffers() {
    return uniformBuffer.device;
}

SymbolsObject::Buffer& SymbolsObject::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

void SymbolsObject::setTransformation(const math::mat4& transformation) {
    buffer(true).modelMatrix = transpose(transformation);
}

} // moon::implementations
