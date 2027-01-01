#include "depthMap.h"
#include "vkdefault.h"
#include "texture.h"

namespace moon::utils {

DepthMap::DepthMap(const PhysicalDevice& device, const CommandPool& commandPool, const utils::vkDefault::ImageInfo& imageInfo) :
    map(device,
        device.device(),
        imageInfo,
        ImageDescription()
            .set(Format::depth)
            .set(ImageUses{ ImageUse::drawn, ImageUse::read, ImageUse::copyTarget })
            .set(Outside::edge))
{
    const VkClearDepthStencilValue clearValue{ 1.0f, 0 };
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };

    commandPool.submitOnce([&](const CommandBuffer& commandBuffer) {
        for (uint32_t i = 0; i < imageInfo.Count; i++) {
            texture::transitionLayout(commandBuffer, map.image(i),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, 0, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
            vkCmdClearDepthStencilImage(commandBuffer, map.image(i),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearValue, 1, &range);
            texture::transitionLayout(commandBuffer, map.image(i),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                1, 0, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
        }
    });
}

const Attachments& DepthMap::attachments() const {
    return map;
}

}
