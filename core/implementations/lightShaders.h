#ifndef MOON_IMPLEMENTATIONS_LIGHT_SHADERS_H
#define MOON_IMPLEMENTATIONS_LIGHT_SHADERS_H

#include <string>
#include <vector>

#include <interfaces/light.h>

namespace moon::implementations {

// How the lights are drawn, see interfaces::Light::shaders. Each kind of lights has shaders of its own:
// shaders/deferred/<vertex>.vert draws the shape the light falls within, <fragment>.frag lights what the G-buffer has there.
interfaces::LightShaders lightShaders(const std::string& vertex, const std::string& fragment, std::vector<interfaces::Scattering> scatterings);

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_LIGHT_SHADERS_H
