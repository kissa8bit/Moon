#ifndef MOON_UTILS_TEXTURE_H
#define MOON_UTILS_TEXTURE_H

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "buffer.h"
#include "vkdefault.h"
#include "commandPool.h"
#include "device.h"
#include "imageDescription.h"
#include "imageInfo.h"

namespace moon::utils {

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

using Paths = std::vector<std::filesystem::path>;

// A picture for the shaders to read, with its smaller copies, and the way they read it. The commands it is made with copy it
// to the device from the cache, that is to be kept till they are done.
//
// A pixel of it takes four bytes: the format is rgba8Srgb for colours and rgba8 for data.
class Texture {
private:
    utils::vkDefault::Image image;
    utils::vkDefault::ImageView view;
    utils::vkDefault::Sampler textureSampler;
    Buffer cache;

protected:
    // of one picture, or of the six faces of a cube
    void create(
            const PhysicalDevice&           device,
            const CommandBuffer&            commandBuffer,
            Extent                          extent,
            const std::vector<const void*>& pictures,
            Format                          format,
            const TextureSampler&           sampler,
            std::optional<uint32_t>         mipLevels);

public:
    virtual ~Texture() = default;
    Texture() = default;
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    Texture(Texture&&) noexcept = default;
    Texture& operator=(Texture&&) noexcept = default;

    void destroyCache();

    // No mipLevels: down to one pixel.
    Texture(const PhysicalDevice&           device,
            const CommandBuffer&            commandBuffer,
            Extent                          extent,
            const void*                     pixels,
            Format                          format = Format::rgba8Srgb,
            const TextureSampler&           sampler = TextureSampler{},
            std::optional<uint32_t>         mipLevels = std::nullopt);

    Texture(const std::filesystem::path&    path,
            const PhysicalDevice&           device,
            const CommandBuffer&            commandBuffer,
            Format                          format = Format::rgba8Srgb,
            const TextureSampler&           sampler = TextureSampler{},
            std::optional<uint32_t>         mipLevels = std::nullopt);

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

// Of six faces of one size.
class CubeTexture: public Texture {
public:
    CubeTexture() = default;

    CubeTexture(const PhysicalDevice&           device,
                const CommandBuffer&            commandBuffer,
                Extent                          extent,
                const std::vector<const void*>& faces,
                Format                          format = Format::rgba8Srgb,
                const TextureSampler&           sampler = TextureSampler{},
                std::optional<uint32_t>         mipLevels = std::nullopt);

    CubeTexture(const Paths&                    paths,
                const PhysicalDevice&           device,
                const CommandBuffer&            commandBuffer,
                Format                          format = Format::rgba8Srgb,
                const TextureSampler&           sampler = TextureSampler{},
                std::optional<uint32_t>         mipLevels = std::nullopt);

    static CubeTexture createEmpty(const PhysicalDevice&, const CommandPool&, EmptyType type = EmptyType::Black);
    static CubeTexture createEmpty(const PhysicalDevice&, const CommandBuffer&, EmptyType type = EmptyType::Black);
};

}
#endif // MOON_UTILS_TEXTURE_H
