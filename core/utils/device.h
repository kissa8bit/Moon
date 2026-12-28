#ifndef MOON_UTILS_DEVICE_H
#define MOON_UTILS_DEVICE_H

#include <vulkan.h>
#include <string>
#include <vector>
#include <map>
#include <memory>

#include "vkdefault.h"
#include "queue.h"
#include "result.h"
#include "sharedDescriptorPool.h"

namespace moon::utils {

// What to ask of a device beyond what every one has, named as in Vulkan. On by default is what the deferred graphics needs.
struct DeviceFeatures {
    bool independentBlend{ true };      // attachments of one pass are blended differently: the light and its bloom
    bool fillModeNonSolid{ false };     // drawing with lines: the bounding boxes
};

class Device;
using Devices = std::vector<Device>;

class PhysicalDevice{
public:
    using Index = uint64_t;

    struct Properties {
        VkPhysicalDeviceType type{ VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM };
        std::string name{};
        DeviceFeatures features{};
        std::vector<std::string> deviceExtensions{ VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    };

private:
    VkPhysicalDevice descriptor{ VK_NULL_HANDLE };
    Properties props{};
    QueueFamily::Map queueFamilies;
    Devices devices;

    explicit PhysicalDevice(VkPhysicalDevice physicalDevice);
    void createDevice(const QueueRequest& queueRequest);

public:
    // The first discrete one there is, or the first of all, with its logical device made. The features it lacks are
    // left out, see properties().
    static PhysicalDevice choose(VkInstance instance, const DeviceFeatures& features = {});

    PhysicalDevice() = default;
    PhysicalDevice& operator=(const PhysicalDevice& other) = delete;
    PhysicalDevice(const PhysicalDevice& other) = delete;
    PhysicalDevice& operator=(PhysicalDevice&& other);
    PhysicalDevice(PhysicalDevice&& other);
    void swap(PhysicalDevice& other);

    bool presentSupport(VkSurfaceKHR surface) const;

    operator VkPhysicalDevice() const;
    const Device& device(Index index = 0) const;
    const Properties& properties() const;
};

class Device {
private:
    VkPhysicalDevice physicalDevice{ VK_NULL_HANDLE };
    VkDevice descriptor{ VK_NULL_HANDLE };
    std::map<QueueFamily::Index, std::vector<Queue>> queueMap;
    std::map<DescriptorPoolType, std::unique_ptr<SharedDescriptorPool>> descriptorPools;

public:
    ~Device();
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept;
    Device& operator=(Device&& other) noexcept;
    void swap(Device& other) noexcept;

    Device(VkPhysicalDevice physicalDevice, const PhysicalDevice::Properties& properties, const QueueFamily::Map& queueFamilies, const QueueRequest& queueRequest);
    operator const VkDevice& () const;
    operator const VkDevice* () const;

    Result waitIdle() const;

    Queue operator()(QueueFamily::Index familyIndex, QueueIndex queueIndex) const;
    SharedDescriptorPool& descriptorPool(DescriptorPoolType type) const;
};

}
#endif // MOON_UTILS_DEVICE_H
