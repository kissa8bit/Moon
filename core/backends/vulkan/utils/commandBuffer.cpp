#include "commandBuffer.h"

#include "buffer.h"
#include "result.h"
#include "vkdefault.h"

namespace moon::utils {

namespace {

void beginCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferUsageFlags flags) {
    VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = flags;
    Result(vkBeginCommandBuffer(commandBuffer, &beginInfo)).check();
}

constexpr VkPipelineStageFlags shadersReadingImages = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

struct StateInfo {
    VkImageLayout layout;
    VkPipelineStageFlags stages;
    VkAccessFlags access;
};

StateInfo infoOf(ImageState state) {
    switch (state) {
        case ImageState::unknown: break;
        case ImageState::read: return { VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, shadersReadingImages, VK_ACCESS_SHADER_READ_BIT };
        case ImageState::written: return { VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
        case ImageState::copySource: return { VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT };
        case ImageState::copyTarget: return { VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT };
        case ImageState::shown: return { VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT };
    }
    return { VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0 };
}

void memoryBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags from, VkAccessFlags written, VkPipelineStageFlags to, VkAccessFlags used) {
    VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = written;
        barrier.dstAccessMask = used;
    vkCmdPipelineBarrier(commandBuffer, from, to, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

}

CommandBuffer::CommandBuffer(VkCommandBuffer commandBuffer) : commandBuffer(commandBuffer) {}

void CommandBuffer::begin() const {
    beginCommandBuffer(commandBuffer, 0);
}

void CommandBuffer::beginOnce() const {
    beginCommandBuffer(commandBuffer, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
}

void CommandBuffer::end() const {
    Result(vkEndCommandBuffer(commandBuffer)).check();
}

void CommandBuffer::bindVertexBuffer(const Buffer& vertices) const {
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commandBuffer, 0, 1, &static_cast<const VkBuffer&>(vertices), &offset);
}

void CommandBuffer::bindIndexBuffer(const Buffer& indices, IndexType type) const {
    vkCmdBindIndexBuffer(commandBuffer, indices, 0, type == IndexType::uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

void CommandBuffer::draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex) const {
    vkCmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, 0);
}

void CommandBuffer::drawIndexed(uint32_t indexCount, uint32_t firstIndex) const {
    vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, 0, 0);
}

void CommandBuffer::drawIndirect(const Buffer& arguments, size_t offset) const {
    static_assert(sizeof(DrawArguments) == sizeof(VkDrawIndirectCommand));
    vkCmdDrawIndirect(commandBuffer, arguments, offset, 1, sizeof(DrawArguments));
}

void CommandBuffer::dispatch(uint32_t x, uint32_t y) const {
    vkCmdDispatch(commandBuffer, x, y, 1);
}

void CommandBuffer::copy(const Buffer& from, const Buffer& to) const {
    const VkBufferCopy region{ 0, 0, from.size() };
    vkCmdCopyBuffer(commandBuffer, from, to, 1, &region);
}

void CommandBuffer::waitForCopies() const {
    memoryBarrier(commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
}

void CommandBuffer::waitForCompute() const {
    memoryBarrier(commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void CommandBuffer::transition(const std::vector<ImageTransition>& transitions) const {
    std::vector<VkImageMemoryBarrier> barriers;
    VkPipelineStageFlags before = 0, after = 0;
    for (const auto& [image, stateBefore, stateAfter, isDepth] : transitions) {
        const auto from = infoOf(stateBefore), to = infoOf(stateAfter);
        before |= from.stages;
        after |= to.stages;
        const VkImageAspectFlags aspect = isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        auto& barrier = barriers.emplace_back();
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcAccessMask = from.access;
            barrier.dstAccessMask = to.access;
            barrier.oldLayout = from.layout;
            barrier.newLayout = to.layout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image;
            barrier.subresourceRange = { aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS };
    }
    vkCmdPipelineBarrier(commandBuffer, before, after, 0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(barriers.size()), barriers.data());
}

void CommandBuffer::clear(VkImage image) const {
    transition({ { image, ImageState::read, ImageState::copyTarget } });
    const VkClearColorValue color{};
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS };
    vkCmdClearColorImage(commandBuffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    transition({ { image, ImageState::copyTarget, ImageState::read } });
}

void CommandBuffer::clearDepth(VkImage image) const {
    transition({ { image, ImageState::unknown, ImageState::copyTarget, true } });
    const VkClearDepthStencilValue farthest{ 1.0f, 0 };
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS };
    vkCmdClearDepthStencilImage(commandBuffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farthest, 1, &range);
    transition({ { image, ImageState::copyTarget, ImageState::read, true } });
}

CommandBuffer::operator const VkCommandBuffer&() const {
    return commandBuffer;
}

FrameCommandBuffer::FrameCommandBuffer(VkCommandBuffer commandBuffer, ResourceIndex resourceIndex)
    : CommandBuffer(commandBuffer), index(resourceIndex)
{}

ResourceIndex FrameCommandBuffer::resourceIndex() const {
    return index;
}

CommandBuffers::CommandBuffers(const std::vector<VkCommandBuffer>& handles) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(handles.size()); i++) {
        commandBuffers.emplace_back(handles[i], ResourceIndex(i));
    }
}

const FrameCommandBuffer& CommandBuffers::operator[](ResourceIndex resourceIndex) const {
    return commandBuffers.at(resourceIndex.get());
}

uint32_t CommandBuffers::count() const {
    return static_cast<uint32_t>(commandBuffers.size());
}

}
