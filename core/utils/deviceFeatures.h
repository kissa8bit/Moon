#ifndef MOON_UTILS_DEVICEFEATURES_H
#define MOON_UTILS_DEVICEFEATURES_H

namespace moon::utils {

// What to ask of a device beyond what every one has, named as in Vulkan. On by default is what the deferred graphics needs.
struct DeviceFeatures {
    bool independentBlend{ true };      // attachments of one pass are blended differently: the light and its bloom
};

} // moon::utils

#endif // MOON_UTILS_DEVICEFEATURES_H
