#include "medium.h"

namespace moon::interfaces {

utils::Bindings Medium::bindings() {
    return { { utils::Binding::uniformBuffer, utils::Binding::fragment } };
}

} // moon::interfaces
