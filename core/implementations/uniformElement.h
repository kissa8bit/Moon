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

// The same of what is one for the scene: it has no set of its own, see interfaces::SceneSets.
template<typename Interface, typename Data>
class SceneUniform : public Interface {
public:
    using Buffer = Data;

    Buffer& change() {
        uniform.raiseFlags();
        return data;
    }
    const Buffer& buffer() const { return data; }

    utils::ShaderResource resource(uint32_t frame) const override { return uniform.buffers().at(frame); }

private:
    Data data{};
    utils::UniformBuffer uniform;

    void create(const utils::PhysicalDevice& device, uint32_t imageCount) override { uniform = utils::UniformBuffer(device, imageCount, sizeof(Data)); }
    void update(const utils::FrameCommandBuffer& commandBuffer) override { uniform.update(commandBuffer, &data); }
};

} // moon::implementations

#endif // MOON_IMPLEMENTATIONS_UNIFORM_ELEMENT_H
