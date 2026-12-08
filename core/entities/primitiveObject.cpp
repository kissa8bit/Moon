#include "primitiveObject.h"

namespace moon::entities {

PrimitiveObject::PrimitiveObject(interfaces::PrimitiveModel* model)
    : transformational::Object(), m_object(model)
{}

bool PrimitiveObject::isEnable() const {
    return m_object.objectMask().property().has(interfaces::ObjectProperty::enable);
}

PrimitiveObject& PrimitiveObject::setEnable(const bool enable) {
    m_object.objectMask().set(interfaces::ObjectProperty::enable, enable);
    return *this;
}

PrimitiveObject& PrimitiveObject::setShape(const math::vec4& shape) {
    m_object.buffer(true).shape = shape;
    return *this;
}

PrimitiveObject& PrimitiveObject::setSeed(const float seed) {
    m_object.buffer(true).seed = seed;
    return *this;
}

PrimitiveObject& PrimitiveObject::setPatternAngle(const float angle) {
    m_object.buffer(true).patternAngle = angle;
    return *this;
}

PrimitiveObject& PrimitiveObject::setPatternDepth(const float depth) {
    m_object.buffer(true).patternDepth = depth;
    return *this;
}

PrimitiveObject& PrimitiveObject::setColor(std::optional<math::vec4> constant, std::optional<math::vec4> factor) {
    if (constant.has_value()) m_object.buffer(true).base.constant = constant.value();
    if (factor.has_value()) m_object.buffer(true).base.factor = factor.value();
    return *this;
}

PrimitiveObject& PrimitiveObject::setBloom(const math::vec4& color) {
    m_object.buffer(true).bloom.constant = color;
    return *this;
}

PrimitiveObject& PrimitiveObject::setAccent(const math::vec4& color) {
    m_object.buffer(true).accent = color;
    return *this;
}

} // moon::entities
