#ifndef MOON_GRAPHICS_MANAGER_GRAPHICSLAYERS_H
#define MOON_GRAPHICS_MANAGER_GRAPHICSLAYERS_H

#include <list>

#include "graphicsInterface.h"

namespace moon::graphicsManager {

class GraphicsLayers;

// The place of a graphics module in the window among the others. Every call returns the layer again, they make a chain:
//     app.setGraphics(&preview).above(&game).hide();
class Layer {
public:
    // right over the other one or right under it; both have to be linked to the same manager
    Layer& above(const GraphicsInterface* other);
    Layer& below(const GraphicsInterface* other);
    Layer& toTop();
    Layer& toBottom();

    // A hidden one is neither updated nor drawn, it costs nothing. It keeps its place and goes with the size of
    // the window: it may be shown and hidden at any frame.
    Layer& show(bool shown = true);
    Layer& hide();
    bool isShown() const;

private:
    friend class GraphicsLayers;
    Layer(GraphicsLayers& layers, const GraphicsInterface* graphics) : layers(&layers), graphics(graphics) {}

    GraphicsLayers* layers{ nullptr };
    const GraphicsInterface* graphics{ nullptr };
};

// The modules linked to a manager, from the bottom one to the top one: they are drawn one over another in this order.
class GraphicsLayers {
public:
    struct Entry {
        GraphicsInterface* graphics{ nullptr };
        bool shown{ true };
    };
    using Entries = std::list<Entry>;

    // on top of those which are there already; one that is there stays in its place
    Layer add(GraphicsInterface* graphics);
    void remove(const GraphicsInterface* graphics);
    Layer layer(const GraphicsInterface* graphics);

    Entries::const_iterator begin() const { return entries.begin(); }
    Entries::const_iterator end() const { return entries.end(); }

private:
    friend class Layer;
    Entries::iterator find(const GraphicsInterface* graphics);
    void move(const GraphicsInterface* graphics, const GraphicsInterface* other, bool above);

    Entries entries;
};

} // moon::graphicsManager

#endif // MOON_GRAPHICS_MANAGER_GRAPHICSLAYERS_H
