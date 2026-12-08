#include "glow.h"

#include <algorithm>
#include <iterator>

#include <utils/operations.h>

namespace moon::workflows {

namespace {

// of a buffer of the glows at first, it grows in twos
constexpr uint32_t firstGlowsCapacity = 256;

}

GlowGraphics::GlowGraphics(OverlayParameters& parameters, const std::vector<const Glows*>* glowLists)
    : OverlayGraphics(parameters), glowLists(glowLists)
{}

void GlowGraphics::createPipelines() {
    createPipeline({ { ShaderType::Vertex, "glow/glowVert.spv" }, { ShaderType::Fragment, "glow/glowFrag.spv" } },
                   { utils::vkDefault::storageBufferVertexLayoutBinding(1, 1) });
    glowsBuffers.resize(parameters.imageInfo.Count);
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        createGlowsBuffer(i, firstGlowsCapacity);
    }
}

void GlowGraphics::createGlowsBuffer(uint32_t frameNumber, uint32_t capacity) {
    auto& glows = glowsBuffers[frameNumber];
    // written by the host every frame and read once
    glows.buffer = utils::vkDefault::Buffer(physicalDevice, device, capacity * sizeof(Glow),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    glows.capacity = capacity;
    glows.count = 0;

    utils::descriptorSet::Writes writes;
    const VkDescriptorBufferInfo bufferInfo = glows.buffer.descriptorBufferInfo();
    utils::descriptorSet::write(writes, descriptorSets[frameNumber], bufferInfo, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    writes.back().dstBinding = 1;
    utils::descriptorSet::update(device, writes);
}

void GlowGraphics::gatherGlows(uint32_t frameNumber) {
    gathered.clear();
    if (glowLists) {
        for (const auto* list : *glowLists) {
            if (!list) continue;
            // the ones with no size are left out
            std::copy_if(list->begin(), list->end(), std::back_inserter(gathered), [](const Glow& glow) { return glow.place[3] > 0.0f; });
        }
    }

    auto& glows = glowsBuffers[frameNumber];
    const auto count = static_cast<uint32_t>(gathered.size());
    if (count > glows.capacity) {
        uint32_t capacity = glows.capacity;
        while (capacity < count) capacity *= 2;
        // the frame which used the buffer before is finished, as for the objects
        createGlowsBuffer(frameNumber, capacity);
    }
    if (count > 0) {
        glows.buffer.copy(gathered.data(), 0, count * sizeof(Glow));
    }
    glows.count = count;
}

void GlowGraphics::update(utils::ResourceIndex resourceIndex) {
    if (created) {
        const auto frameNumber = resourceIndex.get();
        gatherGlows(frameNumber);
        // the command buffer draws as many glows as there are
        if (glowsBuffers[frameNumber].count != glowsBuffers[frameNumber].recorded) {
            commandBuffers[frameNumber].raiseFlag();
        }
    }
    OverlayGraphics::update(resourceIndex);
}

void GlowGraphics::updateCommandBuffer(utils::ResourceIndex resourceIndex) {
    if (created) {
        auto& glows = glowsBuffers[resourceIndex.get()];
        glows.recorded = glows.count;
    }
    OverlayGraphics::updateCommandBuffer(resourceIndex);
}

void GlowGraphics::draw(VkCommandBuffer commandBuffer, utils::ResourceIndex resourceIndex) {
    const auto count = glowsBuffers[resourceIndex.get()].count;
    if (count == 0) return;
    // a square facing the camera for each, see shaders/glow/glow.vert
    vkCmdDraw(commandBuffer, 6, count, 0, 0);
}

} // moon::workflows
