#include "objectShaders.h"

namespace moon::interfaces {

std::vector<utils::Bindings> ObjectShaders::allBindings(std::vector<utils::Bindings> passBindings) const {
    passBindings.insert(passBindings.end(), objectBindings.begin(), objectBindings.end());
    return passBindings;
}

bool isOutlined(const Object& object) {
    const auto* shaders = object.shaders();
    return shaders && !shaders->outlining.empty() && object.objectMask().has(ObjectProperty::outlining);
}

} // moon::interfaces
