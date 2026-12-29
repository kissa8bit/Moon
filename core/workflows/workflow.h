#ifndef MOON_WORKFLOWS_WORKFLOW_H
#define MOON_WORKFLOWS_WORKFLOW_H

#include <filesystem>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include <vulkan.h>

#include <utils/attachments.h>
#include <utils/commandBuffer.h>
#include <utils/descriptorSets.h>
#include <utils/pipeline.h>
#include <utils/renderPass.h>
#include <utils/vkdefault.h>

namespace moon::workflows {

class Workflow
{
protected:
    VkPhysicalDevice physicalDevice{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};

    utils::RenderPass renderPass;
    utils::Framebuffers framebuffers;

public:
    virtual ~Workflow(){};

    Workflow& setDeviceProp(VkPhysicalDevice physicalDevice, VkDevice device);

    // its images go to the database for the others to read
    virtual void create(utils::AttachmentsDatabase& aDatabase) = 0;
    // when the images of all the others are there
    virtual void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) = 0;
    // The scene has changed, also once after create: the place to make what its new objects and lights need.
    virtual void updateScene() {}
    // Only the commands of the frame, everything they need has been made before. Whose command buffer it is and how often it
    // is recorded is up to the caller.
    virtual void record(const utils::FrameCommandBuffer& commandBuffer) = 0;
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

using WorkflowsMap = std::unordered_map<WorkflowName, std::shared_ptr<Workflow>>;
using ParametersMap = std::unordered_map<ParameterName, Parameters*>;

} // moon::workflows

#endif // MOON_WORKFLOWS_WORKFLOW_H
