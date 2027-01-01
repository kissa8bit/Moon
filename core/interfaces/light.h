#ifndef MOON_INTERFACES_LIGHT_H
#define MOON_INTERFACES_LIGHT_H

#include <vector>
#include <unordered_map>

#include <utils/depthMap.h>
#include <utils/pipeline.h>

#include <math/linearAlgebra.h>

#include "sceneElement.h"

namespace moon::interfaces {

// How the air on the way scatters the light towards the eye, one of the ways.
// The shaders know them by these numbers, see shaders/methods/constants.glsl
enum class Scattering {
    off,
    simple,     // by the medium of the scene, in the pass of the light itself; as if nothing cast shadows in the air
    traced      // by steps along the ray, through the shadow map, see Parameters::scatteringSteps; of the spot lights only so far
};

// How the lights of one kind are drawn. The names of the shaders are paths: absolute, or from the folder of the shaders of
// the pass. The sets they get: 0 - the scene, 1 - the G-buffer, 2 - the light, see Light::bindings.
struct LightShaders {
    utils::ShaderNames drawing{};   // the fragment one writes by writeLight of shaders/interfaces/lightOutput.glsl
    // what it can do with the air, off is among them always: the fragment one gets the way as the constant 0
    std::vector<Scattering> scatterings{ Scattering::off };
};

struct LightProperties {
    bool enableShadow{ false };     // is looked at as the light is bound to the graphics
    Scattering scattering{ Scattering::off };
};

// The application adds lights of its own as heirs of this class: with shaders of their own, see shaders().
class Light : public SceneElement {
private:
    LightProperties lightProperties{};

public:
    LightProperties& properties() { return lightProperties; }
    const LightProperties& properties() const { return lightProperties; }

    // There is one description for all the lights of a kind, and it stays where it is as long as the graphics: the pipelines
    // are made and found by it.
    virtual const LightShaders& shaders() const = 0;

    virtual const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const = 0;
    // after create: the set has it too, a light without shadows is given an empty one
    virtual void setDepthMap(const utils::DepthMap& depthMap) = 0;

    // draws the shape its light falls within: the pass has bound the pipeline and all the sets
    virtual void render(const utils::FrameCommandBuffer& commandBuffer) const = 0;

    // of the space it lights; empty - it has no end
    virtual math::box worldBoundingBox() const { return {}; }
    // whether any of the box may be lit: what is not gives no shadow
    virtual bool isVisible(const math::box&) const { return true; }

    static utils::Bindings bindings();
};

using Lights = std::vector<interfaces::Light*>;
using DepthMaps = std::unordered_map<const interfaces::Light*, utils::DepthMap>;

} // moon::interfaces

#endif // MOON_INTERFACES_LIGHT_H
