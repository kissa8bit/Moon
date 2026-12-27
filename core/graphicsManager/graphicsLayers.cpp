#include "graphicsLayers.h"

#include <algorithm>
#include <iterator>
#include <string>

#include <utils/operations.h>

namespace moon::graphicsManager {

Layer& Layer::above(const GraphicsInterface* other) {
    layers->move(graphics, other, true);
    return *this;
}

Layer& Layer::below(const GraphicsInterface* other) {
    layers->move(graphics, other, false);
    return *this;
}

Layer& Layer::toTop() {
    return layers->entries.empty() ? *this : above(layers->entries.back().graphics);
}

Layer& Layer::toBottom() {
    return layers->entries.empty() ? *this : below(layers->entries.front().graphics);
}

Layer& Layer::show(bool shown) {
    if (const auto entry = layers->find(graphics); CHECK_M(entry != layers->entries.end(), std::string("[ Layer::show ] the graphics is not linked"))) {
        entry->shown = shown;
    }
    return *this;
}

Layer& Layer::hide() {
    return show(false);
}

bool Layer::isShown() const {
    const auto entry = layers->find(graphics);
    return entry != layers->entries.end() && entry->shown;
}

Layer GraphicsLayers::add(GraphicsInterface* graphics) {
    if (find(graphics) == entries.end()) {
        entries.push_back({ graphics });
    }
    return Layer(*this, graphics);
}

void GraphicsLayers::remove(const GraphicsInterface* graphics) {
    entries.remove_if([graphics](const Entry& entry) { return entry.graphics == graphics; });
}

Layer GraphicsLayers::layer(const GraphicsInterface* graphics) {
    return Layer(*this, graphics);
}

GraphicsLayers::Entries::iterator GraphicsLayers::find(const GraphicsInterface* graphics) {
    return std::find_if(entries.begin(), entries.end(), [graphics](const Entry& entry) { return entry.graphics == graphics; });
}

void GraphicsLayers::move(const GraphicsInterface* graphics, const GraphicsInterface* other, bool above) {
    const auto from = find(graphics), to = find(other);
    if (CHECK_M(from != entries.end() && to != entries.end(), std::string("[ GraphicsLayers::move ] the graphics are not linked to the same manager"))) {
        entries.splice(above ? std::next(to) : to, entries, from);
    }
}

} // moon::graphicsManager
