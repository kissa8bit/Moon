#include "graphicsInterface.h"

#include "graphicsManager.h"

namespace moon::graphicsManager {

GraphicsInterface::~GraphicsInterface() {
    detach();
}

void GraphicsInterface::detach() {
    if (link.manager) {
        link.manager->removeGraphics(this);
    }
}

} // moon::graphicsManager
