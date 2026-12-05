#include "primitiveObject.h"

namespace moon::implementations {

PrimitiveObject::PrimitiveObject(interfaces::PrimitiveModel* model)
    :   interfaces::Object(
            interfaces::ObjectMask(interfaces::ObjectType::primitive, interfaces::ObjectProperty::enable),
            model
        ),
        uniformBuffer(&hostBuffer, sizeof(hostBuffer))
{
    hostBuffer.modelMatrix = math::mat4::identity();
}

void PrimitiveObject::update(utils::ResourceIndex resourceIndex, VkCommandBuffer commandBuffer) {
    uniformBuffer.update(resourceIndex, commandBuffer);
}

void PrimitiveObject::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptorSetLayout = BaseObject::createDescriptorSetLayout(device.device());
    descriptorPool = utils::vkDefault::DescriptorPool(device.device(), { &descriptorSetLayout }, imageCount);
    descriptors = descriptorPool.allocateDescriptorSets(descriptorSetLayout, imageCount);
    for (size_t i = 0; i < imageCount; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptors.at(i), uniformBuffer.device.at(i).descriptorBufferInfo());
        utils::descriptorSet::update(device.device(), writes);
    }
}

void PrimitiveObject::create(const utils::PhysicalDevice& device, VkCommandPool, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);
    createDescriptors(device, imageCount);
}

utils::Buffers& PrimitiveObject::buffers() {
    return uniformBuffer.device;
}

PrimitiveObject::Buffer& PrimitiveObject::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

void PrimitiveObject::setTransformation(const math::mat4& transformation) {
    buffer(true).modelMatrix = transpose(transformation);
}

} // moon::implementations
