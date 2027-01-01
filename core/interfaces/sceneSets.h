#ifndef MOON_INTERFACES_SCENE_SETS_H
#define MOON_INTERFACES_SCENE_SETS_H

#include <vector>

#include <utils/passDescriptorSets.h>

#include "camera.h"
#include "medium.h"

namespace moon::interfaces {

// The set 0 of the passes: what is one for the whole scene, the camera at the binding 0 and the medium at 1.
class SceneSets {
private:
    utils::PassDescriptorSets descriptorSets;
    std::vector<bool> outdated;     // by the number of the frame

public:
    SceneSets() = default;
    SceneSets(const utils::Device& device, uint32_t imageCount);

    // another camera or medium is bound: the commands of all the frames are to be recorded anew
    void requestUpdate();
    // writes the set of the frame if it was asked for, before its commands are recorded: till then the GPU may read it
    void update(utils::ResourceIndex resourceIndex, const Camera& camera, const Medium& medium);

    const utils::DescriptorSet& at(const utils::FrameCommandBuffer& commandBuffer) const;

    static utils::Bindings bindings();
};

} // moon::interfaces

#endif // MOON_INTERFACES_SCENE_SETS_H
