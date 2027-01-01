#include "sharedDescriptorPool.h"

#include <utility>

namespace moon::utils {

SharedDescriptorPool::SharedDescriptorPool(VkDevice device, uint32_t ownersPerBlock)
    : device(device), ownersPerBlock(ownersPerBlock)
{}

SharedDescriptorPool::Sets SharedDescriptorPool::allocate(const Bindings& bindings, uint32_t setsPerOwner) {
    Kind& kind = kindOf(bindings, setsPerOwner);
    if (kind.free.empty()) addBlock(kind);

    Sets sets(std::move(kind.free.back()), &kind);
    kind.free.pop_back();
    return sets;
}

SharedDescriptorPool::Sets SharedDescriptorPool::allocateOne(const Bindings& bindings, const ShaderResources& resources) {
    Sets sets = allocate(bindings, 1);
    sets.write(0, resources);
    return sets;
}

SharedDescriptorPool::Kind& SharedDescriptorPool::kindOf(const Bindings& bindings, uint32_t setsPerOwner) {
    for (Kind& kind : kinds) {
        if (kind.layout.bindings == bindings && kind.setsPerOwner == setsPerOwner) return kind;
    }
    Kind& kind = kinds.emplace_back();
    kind.setsPerOwner = setsPerOwner;
    kind.layout = vkDefault::DescriptorSetLayout(device, bindings);
    return kind;
}

void SharedDescriptorPool::addBlock(Kind& kind) {
    auto& block = kind.blocks.emplace_back(vkDefault::DescriptorPool(device, { &kind.layout }, ownersPerBlock * kind.setsPerOwner));
    for (uint32_t i = 0; i < ownersPerBlock; i++) {
        kind.free.push_back(block.allocateDescriptorSets(kind.layout, kind.setsPerOwner));
    }
}

SharedDescriptorPool::Sets::Sets(DescriptorSets sets, Kind* kind)
    : sets(std::move(sets)), kind(kind)
{}

SharedDescriptorPool::Sets::~Sets() {
    if (kind) kind->free.push_back(std::move(sets));
}

SharedDescriptorPool::Sets::Sets(Sets&& other) noexcept
    : sets(std::move(other.sets)), kind(std::exchange(other.kind, nullptr))
{}

SharedDescriptorPool::Sets& SharedDescriptorPool::Sets::operator=(Sets&& other) noexcept {
    std::swap(sets, other.sets);
    std::swap(kind, other.kind);
    return *this;
}

const DescriptorSet& SharedDescriptorPool::Sets::at(const FrameCommandBuffer& commandBuffer) const {
    return sets.size() == 1 ? sets.front() : sets.at(commandBuffer.resourceIndex().get());
}

void SharedDescriptorPool::Sets::write(uint32_t frame, const ShaderResources& resources, uint32_t firstBinding) const {
    kind->layout.write(sets.at(frame), resources, firstBinding);
}

}
