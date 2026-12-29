#include "rayTracingGraphics.h"

#include <cstring>

#include <utils/vkdefault.h>
#include <utils/buffer.h>
#include <utils/texture.h>

#include <graphicsManager/graphicsManager.h>

namespace moon::rayTracingGraphics {

RayTracingGraphics::RayTracingGraphics(const std::filesystem::path& shadersPath, const std::filesystem::path& workflowsShadersPath, VkExtent2D extent)
    : shadersPath(shadersPath), workflowsShadersPath(workflowsShadersPath), extent(extent) {
    setExtent(extent);
}

RayTracingGraphics::~RayTracingGraphics() {
    detach();
}

RayTracingGraphics::ImageResource::ImageResource(const std::string& id, const moon::utils::PhysicalDevice& phDevice, const moon::utils::vkDefault::ImageInfo& imageInfo){
    this->id = id;

    host.resize(imageInfo.Extent.width * imageInfo.Extent.height);

    hostDevice = utils::vkDefault::Buffer(
        phDevice,
        phDevice.device(),
        sizeof(uint32_t) * host.size(),
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    device = utils::Attachments(
        phDevice,
        phDevice.device(),
        imageInfo,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
}

RayTracingGraphics::ImageResource::ImageResource(ImageResource&& other) noexcept {
    swap(other);
}

RayTracingGraphics::ImageResource& RayTracingGraphics::ImageResource::operator=(ImageResource&& other) noexcept {
    swap(other);
    return *this;
}

void RayTracingGraphics::ImageResource::swap(ImageResource& other) noexcept {
    std::swap(id, other.id);
    std::swap(host, other.host);
    std::swap(hostDevice, other.hostDevice);
    std::swap(device, other.device);
}

void RayTracingGraphics::ImageResource::moveFromHostToHostDevice(VkExtent2D extent){
    hostDevice.copy(host.data());
}

void RayTracingGraphics::ImageResource::copyToDevice(const utils::FrameCommandBuffer& commandBuffer, VkExtent2D extent){
    const auto imageIndex = commandBuffer.resourceIndex().get();
    moon::utils::texture::transitionLayout(commandBuffer, device.image(imageIndex), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 0, 1);
    moon::utils::texture::copy(commandBuffer, hostDevice, device.image(imageIndex), {extent.width, extent.height, 1}, 1);
    moon::utils::texture::transitionLayout(commandBuffer, device.image(imageIndex), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 0, 1);
}

void RayTracingGraphics::reset()
{
    aDatabase.destroy();
    commandPool = utils::CommandPool(link.device->device(), link.resourceCount);
    copyCommandBuffers = commandPool.allocate();
    signalSemaphores.clear();
    for (uint32_t i = 0; i < link.resourceCount; i++) {
        signalSemaphores.emplace_back(link.device->device());
    }

    emptyTexture = utils::Texture::createEmpty(*link.device, commandPool);
    aDatabase.addEmptyTexture(utils::ImageName("black"), &emptyTexture);

    const VkFormat windowFormat = link.manager->getSwapChain().info().Format;
    moon::utils::vkDefault::ImageInfo imageInfo{ link.resourceCount, windowFormat, extent, VK_SAMPLE_COUNT_1_BIT };

    color = ImageResource("color", *link.device, imageInfo);
    aDatabase.addAttachmentData(utils::AttachmentName(color.id), &color.device);

    bloom = ImageResource("bloom", *link.device, imageInfo);
    aDatabase.addAttachmentData(utils::AttachmentName(bloom.id), &bloom.device);

    auto spreadInfo = imageInfo;
        spreadInfo.Format = VK_FORMAT_R16G16B16A16_SFLOAT;
    spreadBloom = utils::Attachments(*link.device, link.device->device(), spreadInfo, moon::workflows::BloomGraphics::usage, { {0.0f, 0.0f, 0.0f, 0.0f} }, utils::vkDefault::edgeSampler());

    bloomParams.inOut.bloom = utils::AttachmentName("spreadBloom");
    aDatabase.addAttachmentData(bloomParams.inOut.bloom, &spreadBloom);
    bloomParams.enable = bloomEnable;
    bloomParams.attachmentsCount = 8;
    bloomParams.imageInfo = imageInfo;
    bloomParams.shadersPath = workflowsShadersPath;

    bloomGraph = std::make_unique<moon::workflows::BloomGraphics>(bloomParams);
    bloomGraph->setDeviceProp(*link.device, link.device->device());
    bloomGraph->create(aDatabase);
    bloomGraph->updateDescriptors(aDatabase);

    moon::utils::vkDefault::ImageInfo bbInfo{ link.resourceCount, windowFormat, extent, VK_SAMPLE_COUNT_1_BIT};
    std::string bbId = "bb";
    bbGraphics.create(*link.device, link.device->device(), bbInfo, shadersPath);
    aDatabase.addAttachmentData(utils::AttachmentName(bbId), &bbGraphics.getAttachments());

    RayTracingLinkParameters linkParams;
    linkParams.in.color = utils::AttachmentName(color.id);
    linkParams.in.bloom = bloomParams.inOut.bloom;
    linkParams.in.boundingBox = utils::AttachmentName(bbId);
    linkParams.shadersPath = shadersPath;
    linkParams.resourceCount = link.resourceCount;

    linkMember = RayTracingLink(link.device->device(), linkParams, link.window, aDatabase);

    rayTracer.create();
}

void RayTracingGraphics::copyBloom(const utils::FrameCommandBuffer& commandBuffer) {
    const auto frame = commandBuffer.resourceIndex().get();
    const auto& from = bloom.device.image(frame);
    const auto& to = spreadBloom.image(frame);

    utils::texture::transitionLayout(commandBuffer, from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 1, 0, 1);
    utils::texture::transitionLayout(commandBuffer, to, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, 0, 1);
    VkImageBlit region{};
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.srcOffsets[1] = { static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1 };
        region.dstSubresource = region.srcSubresource;
        region.dstOffsets[1] = region.srcOffsets[1];
    vkCmdBlitImage(commandBuffer, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_NEAREST);
    utils::texture::transitionLayout(commandBuffer, to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1, 0, 1);
}

utils::Semaphores RayTracingGraphics::prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores)
{
    rayTracer.update();
    bbGraphics.update(resourceIndex);

    rayTracer.calculateImage(color.host.data(), bloom.host.data());

    color.moveFromHostToHostDevice(extent);
    bloom.moveFromHostToHostDevice(extent);

    const auto& commandBuffer = copyCommandBuffers[resourceIndex];
    commandBuffer.beginOnce();
    color.copyToDevice(commandBuffer, extent);
    bloom.copyToDevice(commandBuffer, extent);
    bbGraphics.render(commandBuffer);
    copyBloom(commandBuffer);
    bloomGraph->record(commandBuffer);
    commandBuffer.end();

    const auto& signalSem = signalSemaphores.at(resourceIndex.get());
    const auto queue = link.device->device()(0, 0);
    queue.submit({
        .commandBuffers = { commandBuffer },
        .wait = waitSemaphores,
        .waitStages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        .signal = { signalSem }
    });
    queue.waitIdle();

    return {signalSem};
}

void RayTracingGraphics::setEnableBoundingBox(bool enable){
    bbGraphics.setEnable(enable);
}

void RayTracingGraphics::setEnableBloom(bool enable){
    bloomEnable = enable;
}

void RayTracingGraphics::setBlitFactor(const float& blitFactor){
    (void)blitFactor;
}

void RayTracingGraphics::setExtent(VkExtent2D extent){
    this->extent = extent;
    rayTracer.setExtent(extent.width, extent.height);
}

void RayTracingGraphics::bind(cuda::rayTracing::Object* obj) {
    rayTracer.bind(obj);
}

void RayTracingGraphics::setCamera(cuda::rayTracing::Devicep<cuda::rayTracing::Camera>* cam){
    rayTracer.setCamera(cam);
    bbGraphics.bind(cam);
}

void RayTracingGraphics::clearFrame(){
    rayTracer.clearFrame();
}

void RayTracingGraphics::buildTree(){
    rayTracer.buildTree();
}

void RayTracingGraphics::buildBoundingBoxes(bool primitive, bool tree, bool onlyLeafs){
    using namespace cuda::rayTracing;
    using NodePtr = KDNode<std::vector<const Primitive*>::iterator>*;

    bbGraphics.clear();

    std::random_device rdev;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    // Transform a local-space AABB to a world-space AABB via toWorld.
    auto transformBox = [](const box& local, const mat4f& M, const vec4f& col) {
        box world;
        for (int m = 0; m < 8; m++) {
            const vec4f c(
                (m & 1) ? local.max[0] : local.min[0],
                (m & 2) ? local.max[1] : local.min[1],
                (m & 4) ? local.max[2] : local.min[2],
                1.0f);
            const vec4f wc = M * c;
            world.min = min(world.min, wc);
            world.max = max(world.max, wc);
        }
        return cbox(world, col);
    };

    // Traverse a host KD-tree, emitting boxes in world space.
    using HostTree = KDTree<std::vector<const Primitive*>>;
    auto traverseTree = [&](const HostTree* hostTree, const mat4f& toWorld, const vec4f& col) {
        if (!hostTree->getRoot()) return;
        std::stack<NodePtr> stack;
        stack.push(hostTree->getRoot());
        for (; !stack.empty();) {
            NodePtr top = stack.top(); stack.pop();
            if (!onlyLeafs || !(top->left || top->right))
                bbGraphics.bind(transformBox(top->bbox, toWorld, col));
            if (top->right) stack.push(top->right);
            if (top->left)  stack.push(top->left);
        }
    };

    if (tree) {
        // TLAS: random colour per node — shows object-level bbox hierarchy.
        if (auto* tlasRoot = rayTracer.getTree().getRoot(); tlasRoot) {
            std::stack<NodePtr> stack;
            stack.push(tlasRoot);
            for (; !stack.empty();) {
                NodePtr top = stack.top(); stack.pop();
                if (!onlyLeafs || !(top->left || top->right)) {
                    bbGraphics.bind(cbox(top->bbox, vec4f(dist(rdev), dist(rdev), dist(rdev), 1.0f)));
                }
                if (top->right) stack.push(top->right);
                if (top->left)  stack.push(top->left);
            }
        }

        // Per-object BLAS: local-space KD-trees transformed to world space.
        // Each object gets its own colour so trees are visually distinct.
        for (const auto& info : rayTracer.getBLASInfos()) {
            const vec4f col(dist(rdev), dist(rdev), dist(rdev), 1.0f);
            traverseTree(info.tree, info.toWorld, col);
        }
    }

    if (primitive) {
        // Leaf-level: one box per triangle, in world space.
        for (const auto& info : rayTracer.getBLASInfos()) {
            const vec4f col(dist(rdev), dist(rdev), dist(rdev), 1.0f);
            if (!info.tree->getRoot()) continue;
            std::stack<NodePtr> stack;
            stack.push(info.tree->getRoot());
            for (; !stack.empty();) {
                NodePtr top = stack.top(); stack.pop();
                if (!top->left && !top->right) {
                    for (auto it = top->begin; it != top->end(); ++it)
                        bbGraphics.bind(transformBox((*it)->bbox, info.toWorld, col));
                }
                if (top->right) stack.push(top->right);
                if (top->left)  stack.push(top->left);
            }
        }
    }
}

void RayTracingGraphics::drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const {
    linkMember.draw(commandBuffer);
}

}
