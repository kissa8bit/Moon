#ifndef MOON_INTERFACES_LIGHT_H
#define MOON_INTERFACES_LIGHT_H

#include <optional>
#include <vector>
#include <unordered_map>

#include <vulkan.h>

#include <utils/commandPool.h>
#include <utils/vkdefault.h>
#include <utils/device.h>
#include <utils/depthMap.h>

#include <math/linearAlgebra.h>

#include "masksGeneration.h"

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
	};
FLAG_GENERATOR(LightProperty, LightProperty_Value)
#undef LightProperty_Value

MASK_GENERATOR(LightMask, LightType, LightProperty)

// how the air on the way scatters the light towards the eye
// the shaders know them by these numbers, see defines.glsl
enum class Scattering {
    off,
    simple,     // by the medium of the scene, in the pass of the light itself; as if nothing cast shadows in the air
    traced      // by steps along the ray, through the shadow map, see Parameters::scatteringSteps
};

class Light
{
private:
    Scattering scattering{ Scattering::off };

protected:
    LightMask mask{};

    utils::SharedDescriptorPool::Sets descriptorSets;

public:
    Light(LightMask lightMask);

    virtual ~Light() = default;

    LightMask& lightMask();
    const LightMask& lightMask() const;
    // traced is of the spot lights only so far: off for the others, with a warning
    void setScattering(Scattering value);
    Scattering getScattering() const;
    const VkDescriptorSet& getDescriptorSet(utils::ResourceIndex resourceIndex) const;

    virtual utils::Buffers& buffers() = 0;
    virtual void create(const utils::PhysicalDevice& device, const utils::CommandPool& commandPool, uint32_t imageCount) = 0;
    virtual void update(const utils::FrameCommandBuffer& commandBuffer) = 0;
    virtual void render(const utils::FrameCommandBuffer& commandBuffer, const utils::vkDefault::DescriptorSets& descriptorSet, VkPipelineLayout pipelineLayout, VkPipeline pipeline) = 0;

    virtual void setTransformation(const math::mat4& transformation) = 0;
    virtual std::optional<math::Frustum> frustum() const { return {}; }
    virtual bool isVisibleFrom(const math::Frustum&) const { return true; }

    static utils::vkDefault::DescriptorSetLayout createDescriptorSetLayout(VkDevice device);
};

using Lights = std::vector<interfaces::Light*>;
using DepthMaps = std::unordered_map<const interfaces::Light*, utils::DepthMap>;

} // moon::interfaces

#endif // MOON_INTERFACES_LIGHT_H
