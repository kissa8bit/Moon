#include "gltfmodel.h"
#include "gltfutils.h"

#include <algorithm>
#include <unordered_map>

#include <math/linearAlgebra.h>

namespace moon::models {

namespace {

using Sampler = Clip::Sampler;
using Channel = Clip::Channel;

// A sampler at a moment, between two of its keyframes. Out of them it stands as in the nearest one.
class Moment {
    const Sampler& sampler;
    size_t i0{ 0 }, i1{ 0 };
    float dt{ 0 }, t{ 0 };

    // of a keyframe: the incoming tangents, the values and the outgoing tangents of a spline, only the values of the others
    const math::vec4& output(size_t keyframe, size_t part, size_t value) const {
        const size_t parts = sampler.interpolation == Sampler::CUBICSPLINE ? 3 : 1;
        return sampler.outputs[(parts * keyframe + part) * valueCount() + value];
    }

public:
    Moment(const Sampler& sampler, float time) : sampler(sampler) {
        const auto& times = sampler.times;
        const size_t next = std::upper_bound(times.begin(), times.end(), time) - times.begin();
        i0 = next > 0 ? next - 1 : 0;
        i1 = std::min(next, times.size() - 1);
        dt = times[i1] - times[i0];
        t = dt > 0 ? (time - times[i0]) / dt : 0.0f;
    }

    // the weights are as many as the morph targets, all the rest is one
    size_t valueCount() const {
        return sampler.outputs.size() / sampler.times.size() / (sampler.interpolation == Sampler::CUBICSPLINE ? 3 : 1);
    }

    math::vec4 value(size_t i = 0) const {
        switch (sampler.interpolation) {
            case Sampler::STEP: return output(i0, 0, i);
            case Sampler::LINEAR: return mix(output(i0, 0, i), output(i1, 0, i), t);
            case Sampler::CUBICSPLINE: break;
        }
        const float t2 = t * t, t3 = t2 * t;
        return (2.0f * t3 - 3.0f * t2 + 1.0f) * output(i0, 1, i) + (-2.0f * t3 + 3.0f * t2) * output(i1, 1, i)
             + (t3 - 2.0f * t2 + t) * dt * output(i0, 2, i) + (t3 - t2) * dt * output(i1, 0, i);
    }

    math::quat rotation() const {
        const auto quat = [](const math::vec4& v) { return normalize(math::quat(v[3], v.dvec())); };
        return sampler.interpolation == Sampler::LINEAR ? slerp(quat(output(i0, 0, 0)), quat(output(i1, 0, 0)), t) : quat(value());
    }
};

Sampler loadSampler(const tinygltf::Model& gltfModel, const tinygltf::AnimationSampler& gltfSampler) {
    static const std::unordered_map<std::string, Sampler::Interpolation> interpolations = {
        {"LINEAR", Sampler::LINEAR}, {"STEP", Sampler::STEP}, {"CUBICSPLINE", Sampler::CUBICSPLINE}
    };
    const GltfBufferExtractor<const float*> input(gltfModel, gltfSampler.input), output(gltfModel, gltfSampler.output);
    const bool whole = input.count > 0 && output.count >= input.count && output.count % input.count == 0;
    CHECK_M(whole, "[ GltfModel::loadAnimations ] : the output data must be a multiple of the input data without remainder");

    Sampler sampler{ interpolations.at(gltfSampler.interpolation), { input.data, input.data + input.count }, {} };
    const int components = tinygltf::GetNumComponentsInType(output.type);
    for (size_t i = 0; i < output.count; i++) {
        auto& value = sampler.outputs.emplace_back(0.0f);
        for (int k = 0; k < components; k++) value[k] = output.data[components * i + k];
    }
    return sampler;
}

Pose mix(const Pose& from, const Pose& to, float t) {
    Pose pose;
    pose.translation = math::mix(from.translation, to.translation, t);
    pose.scale = math::mix(from.scale, to.scale, t);
    pose.rotation = normalize(slerp(from.rotation, to.rotation, t));
    for (size_t i = 0; i < to.weights.size(); i++) {
        const float weight = i < from.weights.size() ? from.weights[i] : 0.0f;
        pose.weights.push_back(weight + t * (to.weights[i] - weight));
    }
    return pose;
}

}

void Clip::apply(Poses& poses, float time) const {
    for (const auto& channel : channels) {
        const Moment moment(samplers[channel.sampler], time);
        auto& pose = poses[channel.node];
        switch (channel.path) {
            case Channel::TRANSLATION: pose.translation = moment.value().dvec(); break;
            case Channel::SCALE: pose.scale = moment.value().dvec(); break;
            case Channel::ROTATION: pose.rotation = moment.rotation(); break;
            case Channel::WEIGHTS: {
                pose.weights.resize(moment.valueCount());
                for (size_t i = 0; i < pose.weights.size(); i++) pose.weights[i] = moment.value(i)[0];
                break;
            }
        }
    }
}

void GltfModel::loadAnimations(const tinygltf::Model& gltfModel, const std::vector<uint32_t>& places) {
    static const std::unordered_map<std::string, Channel::Path> paths = {
        {"translation", Channel::TRANSLATION}, {"rotation", Channel::ROTATION}, {"scale", Channel::SCALE}, {"weights", Channel::WEIGHTS}
    };

    for (const auto& gltfAnimation : gltfModel.animations) {
        auto& clip = clips.emplace_back();
        clip.name = gltfAnimation.name;
        for (const auto& gltfSampler : gltfAnimation.samplers) {
            const auto& sampler = clip.samplers.emplace_back(loadSampler(gltfModel, gltfSampler));
            clip.duration = std::max(clip.duration, sampler.times.back());
        }
        for (const auto& gltfChannel : gltfAnimation.channels) {
            const auto path = paths.find(gltfChannel.target_path);
            if (path == paths.end() || isInvalid(gltfChannel.target_node) || isInvalid(gltfChannel.sampler)) continue;
            clip.channels.push_back({ path->second, static_cast<uint32_t>(gltfChannel.sampler), places.at(gltfChannel.target_node) });
        }
    }

    for (auto& instance : instances) {
        auto& animations = instanceAnimations.emplace_back();
        for (const auto& clip : clips) animations.emplace_back(clip, instance);
    }
}

void GltfAnimation::setChangeTime(float time) {
    changeTime = time;
    started = false;
    from.clear();
}

Poses GltfAnimation::startPoses() const {
    Poses poses = instance->poses;
    for (size_t i = 0; i < poses.size(); i++) {
        const auto& rest = instance->tree->nodes[i].rest;
        poses[i] = { rest.translation, rest.scale, rest.rotation, poses[i].weights };   // the weights may be set by hand
    }
    clip->apply(poses, 0.0f);
    return poses;
}

bool GltfAnimation::applyChannels(float time) {
    if (time < changeTime) {
        if (from.empty()) {
            from = instance->poses;
            to = startPoses();
        }
        for (size_t i = 0; i < from.size(); i++) instance->poses[i] = mix(from[i], to[i], time / changeTime);
        return true;
    }

    const bool first = !started;
    if (first) {
        started = true;
        changeTime = 0;     // they change once, not each time the clip begins anew
        instance->poses = startPoses();
    }
    clip->apply(instance->poses, time);
    return first || !clip->channels.empty();
}

void GltfAnimation::updateNodes() {
    instance->update();
}

bool GltfAnimation::update(float time) {
    const bool needUpdate = applyChannels(time);
    if (needUpdate) updateNodes();
    return needUpdate;
}

float GltfAnimation::duration() const {
    return clip->duration;
}

} // moon::models
