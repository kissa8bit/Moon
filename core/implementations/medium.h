#ifndef MOON_IMPLEMENTATIONS_MEDIUM_H
#define MOON_IMPLEMENTATIONS_MEDIUM_H

#include <utils/uniformSet.h>

#include <math/linearAlgebra.h>

#include <interfaces/medium.h>

namespace moon::implementations {

// The air the scene stands in: it weakens the light on its way to the eye by exp(-density * way) and scatters towards the
// eye what it has taken, each light its own and evenly to all sides, see interfaces::Scattering. The density thins out
// upwards by e every height, 0 - it is the same everywhere, and no sky is seen through it then.
class Medium : public interfaces::Medium
{
public:
    // must match Medium in workflows/shaders/__methods__/medium.glsl
    struct Buffer {
        alignas(16) math::vec4 color{ 1.0f };           // linear rgb, what it scatters of the light: white for the mist, not so for a dust
        alignas(16) math::vec3 up{ 0.0f, 1.0f, 0.0f };  // of the scene, a unit vector
        float density{ 0.0f };                          // at the base, per unit of the way; 0 - there is no air
        float base{ 0.0f };                             // along up
        float height{ 0.0f };
        float reach{ 0.0f };                            // there is no air farther from the eye: as far as the scene goes, 0 - without an end
    };

    Buffer& change();
    const Buffer& buffer() const;

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }

private:
    utils::UniformSet<Buffer> uniform;

    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override;
    void update(const utils::FrameCommandBuffer& commandBuffer) override;
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_MEDIUM_H
