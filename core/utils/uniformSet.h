#ifndef MOON_UTILS_UNIFORMSET_H
#define MOON_UTILS_UNIFORMSET_H

#include <utils/commandBuffer.h>
#include <utils/device.h>

#include "uniformBuffer.h"

namespace moon::utils {

// The data something of the scene gives its shaders, as a uniform buffer at the binding 0 of its set, with what lies at the
// other bindings.
template<typename Data>
class UniformSet {
private:
    Data hostData{};
    UniformBuffer uniformBuffer;
    SharedDescriptorPool::Sets sets;

public:
    const Data& data() const { return hostData; }
    // the frames take what is written here when they are drawn
    Data& change() {
        uniformBuffer.raiseFlags();
        return hostData;
    }

    // others - at the bindings from 1 on, the same for all the frames; those of a frame are written by write
    void create(const PhysicalDevice& device, DescriptorPoolType type, const Bindings& bindings, uint32_t imageCount, const ShaderResources& others = {}) {
        uniformBuffer = UniformBuffer(device, imageCount, sizeof(Data));
        sets = device.device().descriptorPool(type).allocate(bindings, imageCount);
        for (uint32_t i = 0; i < imageCount; i++) {
            write(i, { uniformBuffer.buffers().at(i) }, 0);
            write(i, others, 1);
        }
    }
    void write(uint32_t frame, const ShaderResources& resources, uint32_t firstBinding) const {
        sets.write(frame, resources, firstBinding);
    }
    void update(const FrameCommandBuffer& commandBuffer) {
        uniformBuffer.update(commandBuffer, &hostData);
    }

    const DescriptorSet& at(const FrameCommandBuffer& commandBuffer) const { return sets.at(commandBuffer); }
};

} // moon::utils

#endif // MOON_UTILS_UNIFORMSET_H
