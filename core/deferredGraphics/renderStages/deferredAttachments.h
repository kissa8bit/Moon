#ifndef MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
#define MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H

#include <utils/attachments.h>

namespace moon::deferredGraphics {

struct DeferredAttachments {
    // lit
    utils::Attachments image;
    utils::Attachments bloom;
    utils::Attachments air;     // before the surfaces, only when it is separate
    // the G-buffer
    utils::Attachments normal;
    utils::Attachments color;
    utils::Attachments emission;
    utils::Attachments depth;

    // in the order of utils::RenderPass::deferred
    std::vector<const utils::Attachments*> images() const {
        std::vector<const utils::Attachments*> res = lit();
        res.insert(res.end(), { &normal, &color, &emission, &depth });
        return res;
    }

    std::vector<const utils::Attachments*> lit() const {
        if (air.count() == 0) return { &image, &bloom };
        return { &image, &bloom, &air };
    }
};

} // moon::deferredGraphics

#endif // MOON_DEFERRED_GRAPHICS_RENDER_STAGES_DEFERREDATTACHMENTS_H
