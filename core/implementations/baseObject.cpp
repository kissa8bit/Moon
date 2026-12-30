#include "baseObject.h"

namespace moon::implementations {

namespace {

utils::VertexLayout vertexLayoutOf(interfaces::ObjectType type) {
    if (type.has(interfaces::ObjectType::simple)) return interfaces::SimpleVertex::layout();
    if (type.has(interfaces::ObjectType::pbr)) return interfaces::PBRVertex::layout();
    if (type.has(interfaces::ObjectType::animated)) return interfaces::Vertex::layout();
    return {};
}

}

utils::vkDefault::DescriptorSetLayout BaseObject::createDescriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(utils::vkDefault::bufferVertexLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    binding.back().stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

interfaces::ObjectLayouts BaseObject::descriptorSetLayouts() {
    return {                                            // set in the G-buffer pass, one less in the shadow one
        &BaseObject::createDescriptorSetLayout,         // 2
        &interfaces::Skeleton::descriptorSetLayout,     // 3
        &interfaces::MorphWeights::descriptorSetLayout, // 4
        &interfaces::Material::descriptorSetLayout,     // 5
        &interfaces::MorphDeltas::descriptorSetLayout   // 6
    };
}

interfaces::ObjectShaders BaseObject::meshShaders(interfaces::ObjectType type, const utils::ShaderNames& drawing, const utils::ShaderNames& shadow) {
    interfaces::ObjectShaders shaders;
        shaders.drawing = drawing;
        shaders.shadow = shadow;
        shaders.objectLayouts = descriptorSetLayouts();
        shaders.pushConstantSize = sizeof(interfaces::Material::Buffer);
        shaders.vertexLayout = vertexLayoutOf(type);
    return shaders;
}

BaseObject::BaseObject(interfaces::Model* model, uint32_t firstInstance, uint32_t instanceCount)
    :   interfaces::Object(
            interfaces::ObjectMask(
                interfaces::objectTypeFromVertexType(model ? model->vertexType() : interfaces::Model::VertexType{}),
                interfaces::ObjectProperty::enable),
            model,
            { firstInstance, instanceCount }
        ),
        uniformBuffer(&hostBuffer, sizeof(hostBuffer))
{}

void BaseObject::update(const utils::FrameCommandBuffer& commandBuffer) {
    uniformBuffer.update(commandBuffer);
}

void BaseObject::createDescriptors(const utils::PhysicalDevice& device, uint32_t imageCount) {
    descriptors = device.device().descriptorPool(utils::DescriptorPoolType::Objects).allocate(&createDescriptorSetLayout, imageCount);
    for (size_t i = 0; i < imageCount; i++) {
        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptors.at(i), uniformBuffer.device.at(i).descriptorBufferInfo());
        utils::descriptorSet::update(device.device(), writes);
    }
}

void BaseObject::create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) {
    uniformBuffer = utils::UniformBuffer(device, imageCount, uniformBuffer.host, uniformBuffer.size);
    createDescriptors(device, imageCount);
}

BaseObject::Buffer& BaseObject::buffer(bool markDirty) {
    if (markDirty) {
        utils::vkDefault::raiseFlags(uniformBuffer.device);
    }
    return hostBuffer;
}

void BaseObject::setTransformation(const math::mat4& transformation) {
    buffer(true).modelMatrix = transpose(transformation);
}

math::box BaseObject::worldBoundingBox() const {
    const auto* m = model();
    if (!m) return {};
    const auto& local = m->boundingBox();
    if (local.min[0] > local.max[0]) return {};
    // hostBuffer.modelMatrix = transpose(T), so T = transpose(hostBuffer.modelMatrix)
    const auto worldMatrix = math::transpose(hostBuffer.modelMatrix);
    math::box result;
    for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++)
    for (int k = 0; k < 2; k++) {
        const math::vec4 corner{
            (i == 0) ? local.min[0] : local.max[0],
            (j == 0) ? local.min[1] : local.max[1],
            (k == 0) ? local.min[2] : local.max[2],
            1.0f
        };
        const auto wc = worldMatrix * corner;
        result.min = math::min(result.min, wc);
        result.max = math::max(result.max, wc);
    }
    return result;
}

} // moon::implementations