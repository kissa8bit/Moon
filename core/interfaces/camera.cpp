#include "camera.h"

#include <utils/operations.h>

namespace moon::interfaces {

utils::Bindings Camera::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::vertex | utils::Binding::fragment } };
}

} // moon::interfaces
