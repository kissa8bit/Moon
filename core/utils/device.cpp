#include "device.h"
#include "operations.h"

#include <iostream>
#include <iterator>

namespace moon::utils {

namespace {

// Field names of VkPhysicalDeviceFeatures, in declaration order.
constexpr const char* featureNames[] = {
    "robustBufferAccess",
    "fullDrawIndexUint32",
    "imageCubeArray",
    "independentBlend",
    "geometryShader",
    "tessellationShader",
    "sampleRateShading",
    "dualSrcBlend",
    "logicOp",
    "multiDrawIndirect",
    "drawIndirectFirstInstance",
    "depthClamp",
    "depthBiasClamp",
    "fillModeNonSolid",
    "depthBounds",
    "wideLines",
    "largePoints",
    "alphaToOne",
    "multiViewport",
    "samplerAnisotropy",
    "textureCompressionETC2",
    "textureCompressionASTC_LDR",
    "textureCompressionBC",
    "occlusionQueryPrecise",
    "pipelineStatisticsQuery",
    "vertexPipelineStoresAndAtomics",
    "fragmentStoresAndAtomics",
    "shaderTessellationAndGeometryPointSize",
    "shaderImageGatherExtended",
    "shaderStorageImageExtendedFormats",
    "shaderStorageImageMultisample",
    "shaderStorageImageReadWithoutFormat",
    "shaderStorageImageWriteWithoutFormat",
    "shaderUniformBufferArrayDynamicIndexing",
    "shaderSampledImageArrayDynamicIndexing",
    "shaderStorageBufferArrayDynamicIndexing",
    "shaderStorageImageArrayDynamicIndexing",
    "shaderClipDistance",
    "shaderCullDistance",
    "shaderFloat64",
    "shaderInt64",
    "shaderInt16",
    "shaderResourceResidency",
    "shaderResourceMinLod",
    "sparseBinding",
    "sparseResidencyBuffer",
    "sparseResidencyImage2D",
    "sparseResidencyImage3D",
    "sparseResidency2Samples",
    "sparseResidency4Samples",
    "sparseResidency8Samples",
    "sparseResidency16Samples",
    "sparseResidencyAliased",
    "variableMultisampleRate",
    "inheritedQueries",
};
constexpr size_t featureCount = sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32);
static_assert(std::size(featureNames) == featureCount, "VkPhysicalDeviceFeatures changed");

// Keeps only the requested features the device has, so a missing optional one
// (anisotropy, wireframe on many phones) does not fail vkCreateDevice.
VkPhysicalDeviceFeatures supportedOf(VkPhysicalDevice physicalDevice, const VkPhysicalDeviceFeatures& requested, const std::string& deviceName) {
    VkPhysicalDeviceFeatures available{};
    vkGetPhysicalDeviceFeatures(physicalDevice, &available);

    VkPhysicalDeviceFeatures enabled = requested;
    auto* enabledFlags = reinterpret_cast<VkBool32*>(&enabled);
    const auto* availableFlags = reinterpret_cast<const VkBool32*>(&available);
    for (size_t i = 0; i < featureCount; i++) {
        if (enabledFlags[i] && !availableFlags[i]) {
            enabledFlags[i] = VK_FALSE;
            std::cerr << "[ PhysicalDevice ] " << deviceName << " has no " << featureNames[i] << ", going without it" << std::endl;
        }
    }
    return enabled;
}

}


Device::~Device() {
    descriptorPools.clear();
    if (descriptor) {
        vkDestroyDevice(descriptor, nullptr);
    }
    descriptor = VK_NULL_HANDLE;
}

Device::Device(Device&& other) noexcept {
    swap(other);
}

Device& Device::operator=(Device&& other) noexcept {
    swap(other);
    return *this;
}

void Device::swap(Device& other) noexcept {
    std::swap(physicalDevice, other.physicalDevice);
    std::swap(descriptor, other.descriptor);
    std::swap(queueMap, other.queueMap);
    std::swap(descriptorPools, other.descriptorPools);
}

Device::Device(VkPhysicalDevice physicalDevice, const PhysicalDevice::Properties& properties, const QueueFamily::Map& queueFamilies, const QueueRequest& queueRequest)
    : physicalDevice(physicalDevice)
{
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    for (const auto& [index, request] : queueRequest) {
        if (const auto it = queueFamilies.find(index); it != queueFamilies.end()) {
            const auto& queueFamily = it->second;
            auto& queueCreateInfo = queueCreateInfos.emplace_back(VkDeviceQueueCreateInfo{});
            queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queueCreateInfo.queueFamilyIndex = index;
            queueCreateInfo.queueCount = std::min(queueFamily.count(), request);
            queueCreateInfo.pQueuePriorities = queueFamily.queuePriorities.data();
        }
    }

    VkDeviceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
    createInfo.pQueueCreateInfos = queueCreateInfos.data();
    createInfo.pEnabledFeatures = &properties.deviceFeatures;

    std::vector<const char*> enabledExtensionNames;
    enabledExtensionNames.reserve(properties.deviceExtensions.size());
    for (const auto& ext : properties.deviceExtensions) enabledExtensionNames.push_back(ext.c_str());
    createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensionNames.size());
    createInfo.ppEnabledExtensionNames = enabledExtensionNames.empty() ? nullptr : enabledExtensionNames.data();

    CHECK(vkCreateDevice(physicalDevice, &createInfo, nullptr, &descriptor));

    for (const auto& queueCreateInfo : queueCreateInfos) {
        queueMap[queueCreateInfo.queueFamilyIndex] = std::vector<VkQueue>(queueCreateInfo.queueCount);
        for (uint32_t index = 0; index < queueCreateInfo.queueCount; index++) {
            vkGetDeviceQueue(descriptor, queueCreateInfo.queueFamilyIndex, index, &queueMap[queueCreateInfo.queueFamilyIndex][index]);
        }
    }

    // How many owners a block is for: not a limit, the pool adds a block when it runs out.
    const auto addDescriptorPool = [this](DescriptorPoolType type, uint32_t ownersPerBlock) {
        descriptorPools[type] = std::make_unique<SharedDescriptorPool>(descriptor, ownersPerBlock);
    };
    addDescriptorPool(DescriptorPoolType::Objects, 64);
    addDescriptorPool(DescriptorPoolType::Lights, 8);
    addDescriptorPool(DescriptorPoolType::Cameras, 1);
    addDescriptorPool(DescriptorPoolType::Mediums, 2);
    addDescriptorPool(DescriptorPoolType::DepthMaps, 4);
}

Device::operator const VkDevice& () const {
    return descriptor;
}

Device::operator const VkDevice* () const {
    return &descriptor;
}

VkResult Device::waitIdle() const {
    return vkDeviceWaitIdle(descriptor);
}

VkQueue Device::operator()(QueueFamily::Index familyIndex, QueueIndex queueIndex) const {
    if (queueMap.count(familyIndex)) {
        if (const auto& queue = queueMap.at(familyIndex); queue.size() > queueIndex) {
            return queue[queueIndex];
        }
    }
    return VK_NULL_HANDLE;
}

SharedDescriptorPool& Device::descriptorPool(DescriptorPoolType type) const {
    return *descriptorPools.at(type);
}

PhysicalDevice& PhysicalDevice::operator=(PhysicalDevice&& other) {
    swap(other);
    return *this;
};

PhysicalDevice::PhysicalDevice(PhysicalDevice&& other) {
    swap(other);
};

void PhysicalDevice::swap(PhysicalDevice& other) {
    std::swap(descriptor, other.descriptor);
    std::swap(props, other.props);
    std::swap(queueFamilies, other.queueFamilies);
    std::swap(devices, other.devices);
}

PhysicalDevice PhysicalDevice::choose(VkInstance instance, const VkPhysicalDeviceFeatures& deviceFeatures) {
    uint32_t count = 0;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));

    std::vector<VkPhysicalDevice> physicalDevices(count);
    CHECK(vkEnumeratePhysicalDevices(instance, &count, physicalDevices.data()));

    const auto isDiscrete = [](const PhysicalDevice& physicalDevice) {
        return physicalDevice.props.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    };

    PhysicalDevice chosen;
    for (const auto physicalDevice : physicalDevices) {
        PhysicalDevice candidate(physicalDevice, deviceFeatures);
        if (!chosen || (!isDiscrete(chosen) && isDiscrete(candidate))) {
            chosen = std::move(candidate);
        }
    }
    CHECK_M(chosen != VK_NULL_HANDLE, "[ PhysicalDevice::choose ] no suitable device found");

    chosen.createDevice({ {0, 2} });
    return chosen;
}

PhysicalDevice::PhysicalDevice(VkPhysicalDevice physicalDevice, const VkPhysicalDeviceFeatures& deviceFeatures)
    : descriptor(physicalDevice)
{
    uint32_t queueFamilyPropertyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyPropertyCount, nullptr);

    std::vector<VkQueueFamilyProperties> queueFamilyProperties(queueFamilyPropertyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyPropertyCount, queueFamilyProperties.data());

    for (uint32_t index = 0; index < queueFamilyPropertyCount; index++) {
        queueFamilies[index] = QueueFamily(queueFamilyProperties[index]);
    }

    VkPhysicalDeviceProperties physicalDeviceProperties;
    vkGetPhysicalDeviceProperties(physicalDevice, &physicalDeviceProperties);
    props.type = physicalDeviceProperties.deviceType;
    props.name = physicalDeviceProperties.deviceName;

#ifndef DEBUG_PRINT_DISABLE
    // The limits that differ most between phones, for the log of a device we can't hold.
    const auto& limits = physicalDeviceProperties.limits;
    std::cout << "[ PhysicalDevice ] " << props.name
              << ", Vulkan " << VK_API_VERSION_MAJOR(physicalDeviceProperties.apiVersion) << "." << VK_API_VERSION_MINOR(physicalDeviceProperties.apiVersion) << "." << VK_API_VERSION_PATCH(physicalDeviceProperties.apiVersion)
              << ", driver " << physicalDeviceProperties.driverVersion
              << ", maxBoundDescriptorSets " << limits.maxBoundDescriptorSets
              << ", maxMemoryAllocationCount " << limits.maxMemoryAllocationCount
              << ", maxPerStageDescriptorSamplers " << limits.maxPerStageDescriptorSamplers
              << ", maxColorAttachments " << limits.maxColorAttachments << std::endl;
#endif
    props.deviceFeatures = supportedOf(physicalDevice, deviceFeatures, props.name);
}

bool PhysicalDevice::presentSupport(VkSurfaceKHR surface) const
{
    VkBool32 presentSupport = false;
    if(surface){
        for (const auto& [index, _] : queueFamilies){
            VkBool32 support = false;
            CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(descriptor, index, surface, &support));
            presentSupport |= support;
        }
    }
    return presentSupport;
}

void PhysicalDevice::createDevice(const QueueRequest& queueRequest)
{
    devices.emplace_back(descriptor, props, queueFamilies, queueRequest);
}

PhysicalDevice::operator VkPhysicalDevice() const {
    return descriptor;
}

const Device& PhysicalDevice::device(Index index) const {
    return devices.at(index);
}

const PhysicalDevice::Properties& PhysicalDevice::properties() const {
    return props;
}

}
