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
    const auto* m = model();
    if (!m) return {};
    const auto& local = m->boundingBox();
    if (local.min[0] > local.max[0]) return {};
    // the buffer keeps transpose(T)
    const auto worldMatrix = math::transpose(buffer().modelMatrix);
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

std::vector<interfaces::PlacedBox> BaseObject::worldBoxes() const {
    if (!model()) return {};
    auto boxes = model()->boxes(instanceNumber());
    const auto worldMatrix = math::transpose(buffer().modelMatrix);
    for (auto& [_, matrix] : boxes) matrix = worldMatrix * matrix;
    return boxes;
}

} // moon::implementations