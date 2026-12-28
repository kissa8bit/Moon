#ifndef MOON_WORKFLOWS_WORKFLOW_H
#define MOON_WORKFLOWS_WORKFLOW_H

#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <memory>

#include <vulkan.h>

#include <utils/attachments.h>
#include <utils/buffer.h>
#include <utils/commandPool.h>
#include <utils/renderPass.h>
#include <utils/vkdefault.h>

#include <interfaces/objectShaders.h>

namespace moon::workflows {

using interfaces::ShaderType;
using interfaces::ShaderNames;

struct Workbody {
    utils::vkDefault::Pipeline pipeline;
    utils::vkDefault::PipelineLayout pipelineLayout;
    utils::vkDefault::DescriptorSetLayout descriptorSetLayout;

    utils::vkDefault::DescriptorPool descriptorPool;
    utils::vkDefault::DescriptorSets descriptorSets;

    virtual ~Workbody(){};
    virtual void create(const ShaderNames& shadersNames, VkDevice device, VkRenderPass renderPass) = 0;
};

class Workflow
{
protected:
    VkPhysicalDevice physicalDevice{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    bool created{false};

    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;
    utils::CommandBuffers commandBuffers;
    std::vector<bool> outdated;     // whose commands are to be recorded again, by the number of the frame

    virtual void updateCommandBuffer(const utils::FrameCommandBuffer& commandBuffer) = 0;

public:
    virtual ~Workflow(){};

    Workflow& setDeviceProp(VkPhysicalDevice physicalDevice, VkDevice device);

    virtual void create(const utils::CommandPool& commandPool, utils::AttachmentsDatabase& aDatabase) = 0;
    virtual void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) = 0;

    // records the command buffer of the frame again if it was asked for
    virtual void update(utils::ResourceIndex resourceIndex);
    // Asks for that, for all the frames. Called whenever the scene changes and once after create: the place to make what new
    // objects of it need, never while the commands are recorded.
    virtual void requestUpdate();

    // what it sends to the queue
    const utils::CommandBuffers& commands() const;
};

struct Parameters {
    bool enable{false};
    utils::vkDefault::ImageInfo imageInfo;
    std::filesystem::path shadersPath;
};

struct ParameterNameTag {};
struct WorkflowNameTag {}; 

using ParameterName = utils::Name<ParameterNameTag>;
using WorkflowName = utils::Name<WorkflowNameTag>;

using WorkflowNames = std::unordered_set<WorkflowName>;

using ParametersMap = std::unordered_map<ParameterName, Parameters*>;
using WorkflowsMap = std::unordered_map<WorkflowName, std::shared_ptr<workflows::Workflow>>;

} // moon::workflows

#endif // MOON_WORKFLOWS_WORKFLOW_H
