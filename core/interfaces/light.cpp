#include "light.h"

namespace moon::interfaces {

utils::Bindings Light::bindings() {
    return {
        { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },     // the depth map
    };
}

}
