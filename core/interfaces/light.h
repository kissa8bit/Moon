#ifndef MOON_INTERFACES_LIGHT_H
#define MOON_INTERFACES_LIGHT_H

#include <vector>
#include <unordered_map>

#include <utils/depthMap.h>

#include <math/linearAlgebra.h>

#include "masksGeneration.h"
#include "sceneElement.h"

namespace moon::interfaces {

#define LightType_Value		            \
	enum Value : uint32_t {		        \
        spotCircle = 1ul << 0,          \
        spotSquare = 1ul << 1,          \
        pointLight = 1ul << 2,          \
        directional = 1ul << 3,         \
	};
FLAG_GENERATOR(LightType, LightType_Value)
#undef LightType_Value

#define LightProperty_Value		        \
	enum Value : uint32_t {			    \
		non = 0x0,					    \
		enableShadow = 1ul << 0,		\
		simpleScattering = 1ul << 1,	\
		tracedScattering = 1ul << 2,	\
	};
FLAG_GENERATOR(LightProperty, LightProperty_Value)
#undef LightProperty_Value

MASK_GENERATOR(LightMask, LightType, LightProperty)

// How the air on the way scatters the light towards the eye, one of the ways: the mask keeps it as a property.
// The shaders know them by these numbers, see defines.glsl
enum class Scattering {
    off,
    simple,     // by the medium of the scene, in the pass of the light itself; as if nothing cast shadows in the air
    traced      // by steps along the ray, through the shadow map, see Parameters::scatteringSteps; of the spot lights only so far
};
Scattering scatteringOf(const LightMask& mask);
void setScattering(LightMask& mask, Scattering scattering);

class Light : public SceneElement {
protected:
    LightMask mask{};

public:
    Light(LightMask lightMask);

    LightMask& lightMask();
    const LightMask& lightMask() const;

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
