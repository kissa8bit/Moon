#ifndef MOON_INTERFACES_ANIMATED_H
#define MOON_INTERFACES_ANIMATED_H

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace moon::interfaces {

// Of one instance of a model.
class Animation {
public:
    virtual ~Animation() = default;
    virtual void setChangeTime(float changetime) = 0;
    virtual bool applyChannels(float time) = 0;
    virtual void updateNodes() = 0;
    virtual float duration() const = 0;
};

// What a model can do if it moves by itself: such a one is an heir of this class besides Model. It has something to show
// once it is made.
class Animated {
public:
    virtual ~Animated() = default;

    virtual uint32_t animationCount() const = 0;
    virtual std::string_view animationName(uint32_t index) const = 0;
    virtual Animation& animation(uint32_t instanceNumber, uint32_t index) = 0;

    virtual uint32_t morphTargetCount() const = 0;
    virtual std::vector<std::string> morphTargetNames() const = 0;
    virtual float getMorphWeight(uint32_t instanceNumber, uint32_t targetIndex) const = 0;
    virtual void setMorphWeight(uint32_t instanceNumber, uint32_t targetIndex, float weight) = 0;
};

} // moon::interfaces

#endif // MOON_INTERFACES_ANIMATED_H
