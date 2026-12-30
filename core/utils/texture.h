#ifndef MOON_UTILS_TEXTURE_H
#define MOON_UTILS_TEXTURE_H

#include <filesystem>
#include <unordered_map>
#include <optional>

#include <vulkan.h>
#include "buffer.h"
#include "vkdefault.h"
#include "commandPool.h"
#include "device.h"

namespace moon::utils {

// How a shader sees the four bytes of a pixel.
enum class TextureFormat {
    rgba8Srgb,      // colours: they are made linear as they are read
    rgba8           // data, read as they are
};

struct TextureSampler {
    enum class Filter {
        nearest,
        linear
    };
    enum class AddressMode {
        repeat,
        mirroredRepeat,
        clampToEdge
    };

    Filter magFilter{ Filter::linear };
    Filter minFilter{ Filter::linear };
    AddressMode addressModeU{ AddressMode::repeat };
    AddressMode addressModeV{ AddressMode::repeat };
    AddressMode addressModeW{ AddressMode::repeat };
};

struct TextureImage {
    utils::vkDefault::Image image;
    utils::vkDefault::ImageView imageView;
    utils::vkDefault::Sampler sampler;

    int width{ -1 };
    int height{ -1 };
    int channels{ -1 };
    VkDeviceSize size{ 0 };
    float mipLevel{ 0.0f };
    uint32_t mipLevels{ 1 };

    Buffer cache;

    ~TextureImage();
    TextureImage() = default;
    TextureImage(const TextureImage&) = delete;
    TextureImage& operator=(const TextureImage&) = delete;
    TextureImage(TextureImage&&) noexcept;
    TextureImage& operator=(TextureImage&&) noexcept;
    void swap(TextureImage& other) noexcept;

    void makeCache(
            const PhysicalDevice&       device,
            const std::vector<void*>&   buffers);

    VkResult create(
            const PhysicalDevice&       device,
            const CommandBuffer&        commandBuffer,
            VkImageCreateFlags          flags,
            const uint32_t&             imageCount,
            TextureFormat               format,
            const TextureSampler&       textureSampler,
            std::optional<uint32_t>     mipLevelsOpt = std::nullopt);
};

class Texture{
protected:
    utils::vkDefault::Paths paths;
    TextureImage image;

    Texture(const utils::vkDefault::Paths& paths);

public:
    virtual ~Texture() = default;
    Texture() = default;
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    Texture(Texture&&) noexcept;
    Texture& operator=(Texture&&) noexcept;
    void swap(Texture& other) noexcept;

    void destroyCache();

    Texture(const PhysicalDevice&           device,
            const CommandBuffer&            commandBuffer,
            int                             width,
            int                             height,
            void*                           buffer,
            TextureFormat                   format = TextureFormat::rgba8Srgb,
            const TextureSampler&           textureSampler = TextureSampler{},
            std::optional<uint32_t>         mipLevels = std::nullopt);

#ifdef USE_STB_IMAGE
    Texture(const std::filesystem::path&    path,
            const PhysicalDevice&           device,
            const CommandBuffer&            commandBuffer,
            TextureFormat                   format = TextureFormat::rgba8Srgb,
            const TextureSampler&           textureSampler = TextureSampler{},
            std::optional<uint32_t>         mipLevels = std::nullopt);
#endif

    VkImageView imageView() const;
    VkSampler sampler() const;

    enum class EmptyType {
        Black,
        White,
        Transparent
	};

    static Texture createEmpty(const PhysicalDevice&, const CommandPool&, EmptyType type = EmptyType::Black);
    static Texture createEmpty(const PhysicalDevice&, const CommandBuffer&, EmptyType type = EmptyType::Black);
};

using Textures = std::unordered_map<int, Texture>;
using TextureMap = std::unordered_map<std::string, Texture>;

class CubeTexture: public Texture {
public:
    CubeTexture() = default;
    ~CubeTexture() = default;
    CubeTexture(CubeTexture&&) noexcept = default;
    CubeTexture& operator=(CubeTexture&&) noexcept = default;
    CubeTexture(Texture&& texture);

    CubeTexture(const PhysicalDevice&           device,
                const CommandBuffer&            commandBuffer,
                int                             width,
                int                             height,
                const std::vector<void*>&       buffers,
                TextureFormat                   format = TextureFormat::rgba8Srgb,
                const TextureSampler&           textureSampler = TextureSampler{},
                std::optional<uint32_t>         mipLevels = std::nullopt);

#ifdef USE_STB_IMAGE
    CubeTexture(const utils::vkDefault::Paths&      path,
                const PhysicalDevice&               device,
                const CommandBuffer&                commandBuffer,
                TextureFormat                       format = TextureFormat::rgba8Srgb,
                const TextureSampler&               textureSampler = TextureSampler{},
                std::optional<uint32_t>             mipLevels = std::nullopt);
#endif

    static CubeTexture createEmpty(const PhysicalDevice&, const CommandPool&, EmptyType type = EmptyType::Black);
    static CubeTexture createEmpty(const PhysicalDevice&, const CommandBuffer&, EmptyType type = EmptyType::Black);
};

}
#endif // MOON_UTILS_TEXTURE_H
