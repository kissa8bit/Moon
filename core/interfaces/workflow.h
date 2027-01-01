#ifndef MOON_INTERFACES_WORKFLOW_H
#define MOON_INTERFACES_WORKFLOW_H

#include <filesystem>
#include <string>

#include <utils/attachments.h>
#include <utils/commandBuffer.h>
#include <utils/device.h>
#include <utils/vkdefault.h>

namespace moon::interfaces {

// what every workflow is told, each adds its own to it
struct WorkflowParameters {
    bool enable{ false };
    utils::vkDefault::ImageInfo imageInfo;
    std::filesystem::path shadersPath;
};

// One graphic element of the frame: it makes its images from those of the others. What it draws with is its own, when it is
// drawn and by which command buffer is up to the one who holds it.
class Workflow {
public:
    virtual ~Workflow() = default;

    // its images go to the database for the others to read
    virtual void create(const utils::PhysicalDevice& physicalDevice, utils::AttachmentsDatabase& aDatabase) = 0;
    // when the images of all the others are there
    virtual void updateDescriptors(const utils::AttachmentsDatabase& aDatabase) = 0;
    // The scene has changed, also once after create: the place to make what its new objects and lights need.
    virtual void updateScene(const utils::Device& device) {}
    // only the commands of the frame, everything they need has been made before
    virtual void record(const utils::FrameCommandBuffer& commandBuffer) = 0;
};

// The vertex shader of an element that covers the whole picture, drawn by 6 vertices. The fragment one may take its place in the
// picture, from 0 to 1, at the location 0.
std::string fullscreenShader();

} // moon::interfaces

#endif // MOON_INTERFACES_WORKFLOW_H
