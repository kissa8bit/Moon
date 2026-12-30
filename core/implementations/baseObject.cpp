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

utils::Bindings BaseObject::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment } };
}

std::vector<utils::Bindings> BaseObject::meshBindings() {
    return {                                    // set in the G-buffer pass, one less in the shadow one
        BaseObject::bindings(),                 // 2
        interfaces::Skeleton::bindings(),       // 3
        interfaces::MorphWeights::bindings(),   // 4
        interfaces::Material::bindings(),       // 5
        interfaces::MorphDeltas::bindings()     // 6
    };
}

interfaces::ObjectShaders BaseObject::meshShaders(interfaces::ObjectType type, const utils::ShaderNames& drawing, const utils::ShaderNames& shadow) {
    interfaces::ObjectShaders shaders;
        shaders.drawing = drawing;
        shaders.shadow = shadow;
        shaders.objectBindings = meshBindings();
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
    descriptors = device.device().descriptorPool(utils::DescriptorPoolType::Objects).allocate(bindings(), imageCount);
    for (size_t i = 0; i < imageCount; i++) {
        descriptors.write(i, { uniformBuffer.device.at(i) });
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