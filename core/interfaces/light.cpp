#include "light.h"

namespace moon::interfaces {

Scattering scatteringOf(const LightMask& mask) {
    const auto property = mask.property();
    if (property.has(LightProperty::tracedScattering)) return Scattering::traced;
    if (property.has(LightProperty::simpleScattering)) return Scattering::simple;
    return Scattering::off;
}

void setScattering(LightMask& mask, Scattering scattering) {
    mask.set(LightProperty::simpleScattering, scattering == Scattering::simple);
    mask.set(LightProperty::tracedScattering, scattering == Scattering::traced);
}

Light::Light(LightMask lightMask)
    : mask(lightMask)
{}

LightMask& Light::lightMask() {
    return mask;
}

const LightMask& Light::lightMask() const {
    return mask;
}

utils::Bindings Light::bindings() {
    return {
        { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },     // the depth map
    };
}

}
