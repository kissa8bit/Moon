#ifndef MOON_MODELS_GLTFMODEL_ANIMATION_H
#define MOON_MODELS_GLTFMODEL_ANIMATION_H

#include <string>
#include <vector>

#include <math/linearAlgebra.h>

#include <interfaces/model.h>

#include "instance.h"

namespace moon::models {

// An animation as the file gives it, the instances share it.
struct Clip {
    struct Sampler {
        enum Interpolation { LINEAR, STEP, CUBICSPLINE } interpolation{ LINEAR };
        // of the keyframes
        std::vector<float> times;
        std::vector<math::vec4> outputs;
    };

    struct Channel {
        enum Path { TRANSLATION, ROTATION, SCALE, WEIGHTS } path;
        uint32_t sampler;
        uint32_t node;
    };

    std::string name;
    std::vector<Sampler> samplers;
    std::vector<Channel> channels;
    float duration{ 0 };

    // changes in the poses only what the channels drive
    void apply(Poses& poses, float time) const;
};

using Clips = std::vector<Clip>;

class GltfAnimation : public interfaces::Animation {
private:
    const Clip* clip{ nullptr };
    Instance* instance{ nullptr };

    float changeTime{ 0 };
    bool started{ false };
    // while the animations change
    Poses from, to;

    // the nodes the clip does not drive go to rest
    Poses startPoses() const;

public:
    GltfAnimation(const Clip& clip, Instance& instance) : clip(&clip), instance(&instance) {}

    void setChangeTime(float changeTime) override;
    bool applyChannels(float time) override;
    void updateNodes() override;
    bool update(float time) override;
    float duration() const override;
};

using GltfAnimations = std::vector<GltfAnimation>;

} // moon::models

#endif // MOON_MODELS_GLTFMODEL_ANIMATION_H
