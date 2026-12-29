#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H

#include <utils/attachments.h>

namespace moon::deferredGraphics {

struct DeferredAttachments {
    // lit
    utils::Attachments image;
    utils::Attachments bloom;
    // the G-buffer
    utils::Attachments normal;
    utils::Attachments color;
    utils::Attachments emission;
    utils::Attachments depth;

    // in the order of utils::RenderPass::deferred
    std::vector<const utils::Attachments*> images() const { return { &image, &bloom, &normal, &color, &emission, &depth }; }
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
