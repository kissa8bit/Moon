#include "depthMap.h"
#include "vkdefault.h"
#include "operations.h"

namespace moon::utils {

DepthMap::Map::Map(const PhysicalDevice& device, const utils::vkDefault::ImageInfo& imageInfo) :
    attachments(utils::Attachments(
        device,
        device.device(),
        imageInfo,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        { {1.0,0} },
        utils::vkDefault::depthSampler())),
    descriptorSets(device.device().descriptorPool(DescriptorPoolType::DepthMaps).allocate(&DepthMap::createDescriptorSetLayout, imageInfo.Count))
{}

DepthMap::DepthMap(const PhysicalDevice& device, const CommandPool& commandPool, const utils::vkDefault::ImageInfo& imageInfo) :
    map(device, imageInfo),
    imageInfo(imageInfo),
    device(device.device())
{
    const VkClearDepthStencilValue clearValue{ 1.0f, 0 };
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };

    commandPool.submitOnce([&](const CommandBuffer& commandBuffer) {
        for (uint32_t i = 0; i < imageInfo.Count; i++) {
            texture::transitionLayout(commandBuffer, map.attachments.image(i),
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, 0, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
            vkCmdClearDepthStencilImage(commandBuffer, map.attachments.image(i),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearValue, 1, &range);
            texture::transitionLayout(commandBuffer, map.attachments.image(i),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                1, 0, 1, VK_IMAGE_ASPECT_DEPTH_BIT);
        }
    });
}

const utils::vkDefault::DescriptorSets& DepthMap::descriptorSets() const{
    return map.descriptorSets;
}

void DepthMap::update(){
    CHECK_M(descriptorSets().size() == imageInfo.Count, std::string("[ DepthMap::update ] descriptorSets.size() mismatch with imageInfo.Count"));
    CHECK_M(map.attachments.count() == imageInfo.Count, std::string("[ DepthMap::update ] attachments.count() mismatch with imageInfo.Count"));

    for (uint32_t i = 0; i < imageInfo.Count; i++) {
        utils::descriptorSet::Writes writes;
        utils::descriptorSet::write(writes, map.descriptorSets.at(i), map.attachments.descriptorImageInfo(i));
        utils::descriptorSet::update(device, writes);
    }
}

const Attachments& DepthMap::attachments() const {
    return map.attachments;
}

moon::utils::vkDefault::DescriptorSetLayout DepthMap::createDescriptorSetLayout(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> binding;
    binding.push_back(vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(binding.size()), 1));
    return utils::vkDefault::DescriptorSetLayout(device, binding);
}

}
