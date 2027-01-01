#ifndef MOON_UTILS_INSTANCE_H
#define MOON_UTILS_INSTANCE_H

#include <vulkan.h>
#include <vector>

#include "vkdefault.h"
#include "window.h"

namespace moon::utils {

// What the application tells the graphics API about itself, and the debugging of the API: it is on if its layers are there.
class Instance {
private:
    vkDefault::Instance instance;
    struct {
        std::vector<const char*> validationLayers{ "VK_LAYER_KHRONOS_validation" };
        vkDefault::DebugUtilsMessenger messenger;
    } debug;

public:
    // to draw into the windows like this one
    explicit Instance(const Window* window);

    operator const VkInstance&() const;
};

}
#endif // MOON_UTILS_INSTANCE_H
