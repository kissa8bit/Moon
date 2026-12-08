#include "symbolsObject.h"

#include <algorithm>

namespace moon::entities {

namespace {

using Implementation = implementations::SymbolsObject;

uint32_t codeOf(char symbol) {
    if (symbol >= '0' && symbol <= '9') return static_cast<uint32_t>(symbol - '0');
    if (symbol == 'x') return Implementation::times;
    if (symbol == '-') return Implementation::minus;
    return Implementation::space;
}

}

SymbolsObject::SymbolsObject()
    : transformational::Object(), m_object()
{}

float SymbolsObject::width(size_t count, float height) {
    if (count == 0) return 0.0f;
    return height * (float(count) * Implementation::symbolWidth + float(count - 1) * Implementation::symbolGap);
}

bool SymbolsObject::isEnable() const {
    return m_object.objectMask().property().has(interfaces::ObjectProperty::enable);
}

SymbolsObject& SymbolsObject::setEnable(const bool enable) {
    m_object.objectMask().set(interfaces::ObjectProperty::enable, enable);
    return *this;
}

SymbolsObject& SymbolsObject::setText(std::string_view text) {
    auto& buffer = m_object.buffer(true);
    const size_t count = std::min<size_t>(text.size(), Implementation::capacity);
    std::fill(std::begin(buffer.codes), std::end(buffer.codes), 0u);
    for (size_t i = 0; i < count; i++) {
        buffer.codes[i / 4] |= codeOf(text[i]) << (8 * (i % 4));
    }
    buffer.count = static_cast<uint32_t>(count);
    return *this;
}

SymbolsObject& SymbolsObject::setSize(const float height, const float stroke) {
    auto& buffer = m_object.buffer(true);
    buffer.height = height;
    buffer.stroke = stroke;
    return *this;
}

SymbolsObject& SymbolsObject::setColor(const math::vec4& color) {
    m_object.buffer(true).color = color;
    return *this;
}

SymbolsObject& SymbolsObject::setBloom(const math::vec4& color) {
    m_object.buffer(true).bloom = color;
    return *this;
}

SymbolsObject& SymbolsObject::setSurface(const float metallic, const float roughness) {
    auto& buffer = m_object.buffer(true);
    buffer.metallic = metallic;
    buffer.roughness = roughness;
    return *this;
}

SymbolsObject& SymbolsObject::setGlowPaint(const float share) {
    m_object.buffer(true).glowPaint = share;
    return *this;
}

} // moon::entities
