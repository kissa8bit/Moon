#include "baseObject.h"

namespace moon::implementations {

utils::Bindings BaseObject::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment } };
}

BaseObject::BaseObject(interfaces::Model* model, uint32_t instance)
    : UniformElement(interfaces::ObjectProperty::enable, model, instance)
{}

void BaseObject::create(const utils::PhysicalDevice& device, uint32_t imageCount) {
    uniform.create(device, utils::DescriptorPoolType::Objects, bindings(), imageCount);
}

void BaseObject::update(const utils::FrameCommandBuffer& commandBuffer) {
    UniformElement::update(commandBuffer);
    if (model()) model()->update(instanceNumber(), commandBuffer);
}

void BaseObject::setTransformation(const math::mat4& transformation) {
    change().modelMatrix = transpose(transformation);
}

math::box BaseObject::worldBoundingBox() const {
    if (!model()) return {};
    return transformed(math::transpose(buffer().modelMatrix), model()->boundingBox(instanceNumber()));      // the buffer keeps transpose(T)
}

std::vector<interfaces::PlacedBox> BaseObject::worldBoxes() const {
    if (!model()) return {};
    auto boxes = model()->boxes(instanceNumber());
    const auto worldMatrix = math::transpose(buffer().modelMatrix);
    for (auto& [_, matrix] : boxes) matrix = worldMatrix * matrix;
    return boxes;
}

} // moon::implementations