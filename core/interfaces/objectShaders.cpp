#include "objectShaders.h"

namespace moon::interfaces {

std::vector<utils::Bindings> ObjectShaders::allBindings(std::vector<utils::Bindings> passBindings) const {
    passBindings.insert(passBindings.end(), objectBindings.begin(), objectBindings.end());
    return passBindings;
}

const utils::Pipeline* ObjectPipelines::find(const Object& object) const {
    if (const auto* shaders = object.shaders()) {
        const auto found = customs.find(shaders);
        return found != customs.end() ? &found->second : nullptr;
    }
    const auto found = types.find(object.objectMask().type());
    return found != types.end() ? &found->second : nullptr;
}

} // moon::interfaces
