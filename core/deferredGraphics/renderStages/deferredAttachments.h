#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H

#include <utils/attachments.h>

namespace moon::deferredGraphics {

struct DeferredAttachments{
private:
    std::vector<utils::Attachments> attachments;

    class GBuffer {
    public:
        constexpr static uint32_t size() { return depthIndex() + 1; }
        constexpr static uint32_t normalIndex() { return 0; }
        constexpr static uint32_t colorIndex() { return 1; }
        constexpr static uint32_t emissionIndex() { return 2; }
        constexpr static uint32_t depthIndex() { return 3; }
    };

public:
    DeferredAttachments() { attachments.resize(size());}

    constexpr static uint32_t size() {return GBufferOffset() + GBuffer::size();}
    constexpr static uint32_t GBufferOffset() { return bloomIndex() + 1; }
    constexpr static uint32_t imageIndex() { return 0;}
    constexpr static uint32_t bloomIndex() {return 1;}
    constexpr static uint32_t normalIndex() { return GBufferOffset() + GBuffer::normalIndex(); }
    constexpr static uint32_t colorIndex() { return GBufferOffset() + GBuffer::colorIndex(); }
    constexpr static uint32_t emissionIndex() { return GBufferOffset() + GBuffer::emissionIndex(); }
    constexpr static uint32_t depthIndex() { return GBufferOffset() + GBuffer::depthIndex(); }

    utils::Attachments& image() { return attachments[imageIndex()]; }
    utils::Attachments& bloom() { return attachments[bloomIndex()]; }
    utils::Attachments& normal() { return attachments[normalIndex()]; }
    utils::Attachments& color() { return attachments[colorIndex()]; }
    utils::Attachments& emission() { return attachments[emissionIndex()]; }
    utils::Attachments& depth() { return attachments[depthIndex()]; }

    std::vector<const utils::Attachments*> images() const {
        std::vector<const utils::Attachments*> images;
        for (const auto& attachment : attachments) {
            images.push_back(&attachment);
        }
        return images;
    }
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
