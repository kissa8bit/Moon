#include "baseObject.h"

namespace moon::entities {

BaseObject::BaseObject(interfaces::Model* model, uint32_t instance, AnimationConfig animConfig)
    : transformational::Object(), m_object(model, instance), m_animated(dynamic_cast<interfaces::Animated*>(model)), animation(*this)
{
    m_object.objectMask().set(interfaces::ObjectProperty::enable, true);
    m_object.objectMask().set(interfaces::ObjectProperty::enableShadow, true);

    animation.config = animConfig;
    if (animConfig.index >= 0) {
        animation.play(animConfig.index);
    }
}

bool BaseObject::isEnable() const {
    return m_object.objectMask().has(interfaces::ObjectProperty::enable);
}

BaseObject& BaseObject::setEnable(const bool enable) {
    m_object.objectMask().set(interfaces::ObjectProperty::enable, enable);
    return *this;
}

BaseObject& BaseObject::setColor(std::optional<math::vec4> constant, std::optional<math::vec4> factor) {
    if (constant.has_value()) m_object.change().base.constant = constant.value();
    if (factor.has_value()) m_object.change().base.factor = factor.value();
    return *this;
}

BaseObject& BaseObject::setBloom(std::optional<math::vec4> constant, std::optional<math::vec4> factor) {
    if (constant.has_value()) m_object.change().bloom.constant = constant.value();
    if (factor.has_value()) m_object.change().bloom.factor = factor.value();
    return *this;
}

BaseObject& BaseObject::setOutlining(const bool enable, const float width, const math::vec4& color) {
    m_object.objectMask().set(interfaces::ObjectProperty::outlining, enable);
    if (width > 0.0f) m_object.change().outlining.width = width;
    if (math::dot(color, color) > 0.0f) m_object.change().outlining.color = color;
    return *this;
}

// --- Morph targets ---

uint32_t BaseObject::morphTargetCount() const {
    return m_animated ? m_animated->morphTargetCount() : 0;
}

std::vector<std::string> BaseObject::morphTargetNames() const {
    return m_animated ? m_animated->morphTargetNames() : std::vector<std::string>{};
}

float BaseObject::getMorphWeight(uint32_t targetIndex) const {
    return m_animated ? m_animated->getMorphWeight(m_object.instanceNumber(), targetIndex) : 0.0f;
}

void BaseObject::setMorphWeight(uint32_t targetIndex, float weight) {
    if (m_animated) m_animated->setMorphWeight(m_object.instanceNumber(), targetIndex, weight);
}

bool BaseObject::updateAnimation(float dtime) {
    return animation.update(dtime);
}

// --- Animation ---

size_t BaseObject::Animation::count() const {
    return m_owner.m_animated ? m_owner.m_animated->animationCount() : 0;
}

int BaseObject::Animation::current(int layer) const {
    auto it = m_layers.find(layer);
    return it != m_layers.end() ? it->second.animIndex : -1;
}

std::string_view BaseObject::Animation::name(size_t index) const {
    return index < count() ? m_owner.m_animated->animationName(static_cast<uint32_t>(index)) : std::string_view{};
}

interfaces::Animation& BaseObject::Animation::clip(int index) const {
    return m_owner.m_animated->animation(m_owner.m_object.instanceNumber(), static_cast<uint32_t>(index));
}

BaseObject::Animation& BaseObject::Animation::play(int index, std::optional<float> blendTime) {
    return playLayer(0, index, blendTime);
}

BaseObject::Animation& BaseObject::Animation::play(std::string_view animName, std::optional<float> blendTime) {
    return playLayer(0, animName, blendTime);
}

BaseObject::Animation& BaseObject::Animation::playLayer(int layer, int index, std::optional<float> blendTime) {
    if (index < 0 || index >= static_cast<int>(count())) return *this;
    auto& l = m_layers[layer];
    l.animIndex = index;
    l.time = 0.0f;
    l.paused = false;
    m_paused = false;
    const bool instant = (config.transition == AnimationConfig::Transition::Instant);
    const float resolvedBlend = instant ? 0.0f : blendTime.value_or(config.blendTime);
    clip(index).setChangeTime(resolvedBlend);
    return *this;
}

BaseObject::Animation& BaseObject::Animation::playLayer(int layer, std::string_view animName, std::optional<float> blendTime) {
    for (size_t i = 0; i < count(); ++i) {
        if (name(i) == animName) return playLayer(layer, static_cast<int>(i), blendTime);
    }
    return *this;
}

BaseObject::Animation& BaseObject::Animation::stop() {
    m_layers.clear();
    m_paused = false;
    return *this;
}

BaseObject::Animation& BaseObject::Animation::stopLayer(int layer) {
    m_layers.erase(layer);
    return *this;
}

BaseObject::Animation& BaseObject::Animation::pause() {
    m_paused = true;
    return *this;
}

BaseObject::Animation& BaseObject::Animation::resume() {
    m_paused = false;
    return *this;
}

BaseObject::Animation& BaseObject::Animation::setSpeed(float speed) {
    config.speed = speed;
    return *this;
}

bool BaseObject::Animation::update(float dtime) {
    if (m_paused || m_layers.empty()) return false;

    bool needUpdate = false;
    interfaces::Animation* lastApplied = nullptr;

    for (auto& [_, layer] : m_layers) {
        if (layer.paused || layer.animIndex < 0) continue;

        auto& anim = clip(layer.animIndex);
        layer.time += dtime * config.speed;
        if (layer.time > anim.duration()) layer.time = 0.0f;

        if (anim.applyChannels(layer.time)) {
            needUpdate = true;
            lastApplied = &anim;
        }
    }

    if (needUpdate && lastApplied) {
        lastApplied->updateNodes();
    }

    return needUpdate;
}

} // moon::entities
