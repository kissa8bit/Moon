#ifndef MOON_RAY_TRACING_GRAPHICS_RAYTRACINGGRAPHICS
#define MOON_RAY_TRACING_GRAPHICS_RAYTRACINGGRAPHICS

#include <stdint.h>
#include <random>
#include <stack>
#include <memory>

#include <utils/attachmentsDatabase.h>

#include <graphicsManager/graphicsInterface.h>

#include <workflows/bloom.h>

#include <math/linearAlgebra.h>

#include "boundingBoxGraphics.h"
#include "rayTracingLink.h"

#include <cudaRayTracing/graphics/cudaRayTracing.h>

namespace cuda::rayTracing { struct Object;}

namespace moon::rayTracingGraphics {

class RayTracingGraphics : public moon::graphicsManager::GraphicsInterface {
private:
    struct ImageResource{
        std::string id;
        std::vector<uint32_t> host;
        moon::utils::Buffer hostDevice;
        moon::utils::Attachments device;

        ImageResource() = default;
        ImageResource(const std::string& id, const moon::utils::PhysicalDevice& phDevice, const moon::utils::ImageInfo& imageInfo);
        ImageResource(const ImageResource&) = delete;
        ImageResource& operator=(const ImageResource&) = delete;
        ImageResource(ImageResource&&) noexcept;
        ImageResource& operator=(ImageResource&&) noexcept;
        void swap(ImageResource&) noexcept;

        void moveFromHostToHostDevice(moon::utils::Extent extent);
        void copyToDevice(const utils::FrameCommandBuffer& commandBuffer, moon::utils::Extent extent);
    };

    ImageResource color;
    ImageResource bloom;
    moon::utils::Attachments spreadBloom;   // a float copy of it, BloomGraphics works in it

    cuda::rayTracing::RayTracing rayTracer;
    BoundingBoxGraphics bbGraphics;
    std::unique_ptr<moon::workflows::BloomGraphics> bloomGraph;

    moon::utils::Texture emptyTexture;

    std::filesystem::path shadersPath;
    std::filesystem::path workflowsShadersPath;
    moon::utils::Extent extent;

    moon::utils::AttachmentsDatabase    aDatabase;

    utils::CommandPool                commandPool;
    utils::CommandBuffers             copyCommandBuffers;
    utils::Semaphores                 signalSemaphores;

    bool bloomEnable = true;

    moon::workflows::BloomParameters bloomParams;

    RayTracingLink linkMember;

    void copyBloom(const utils::FrameCommandBuffer& commandBuffer);
    utils::Semaphores prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores) override;
    void drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const override;

public:
    RayTracingGraphics(const std::filesystem::path& shadersPath, const std::filesystem::path& workflowsShadersPath, moon::utils::Extent extent);
    ~RayTracingGraphics() override;

    void reset() override;

    void setEnableBoundingBox(bool enable);
    void setEnableBloom(bool enable);
    void setBlitFactor(const float& blitFactor);
    void setExtent(moon::utils::Extent extent);

    void setCamera(cuda::rayTracing::Devicep<cuda::rayTracing::Camera>* cam);
    void bind(cuda::rayTracing::Object* obj);

    void clearFrame();
    void buildTree();
    void buildBoundingBoxes(bool primitive, bool tree, bool onlyLeafs);
};

} // moon::rayTracingGraphics

#endif // MOON_RAY_TRACING_GRAPHICS_RAYTRACINGGRAPHICS

