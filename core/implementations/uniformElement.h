#ifndef MOON_IMPLEMENTATIONS_UNIFORM_ELEMENT_H
#define MOON_IMPLEMENTATIONS_UNIFORM_ELEMENT_H

#include <utils/uniformSet.h>

namespace moon::implementations {

// An element of the scene, of the kind Interface, whose data are in a uniform buffer: Data are as the shaders have them.
template<typename Interface, typename Data>
class UniformElement : public Interface {
public:
    using Buffer = Data;
    using Interface::Interface;

    Buffer& change() { return uniform.change(); }
    const Buffer& buffer() const { return uniform.data(); }

    const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const override { return uniform.at(commandBuffer); }

protected:
    utils::UniformSet<Data> uniform;

    void update(const utils::FrameCommandBuffer& commandBuffer) override { uniform.update(commandBuffer); }
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_UNIFORM_ELEMENT_H
