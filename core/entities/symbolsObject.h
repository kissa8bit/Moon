#ifndef MOON_ENTITIES_SYMBOLS_OBJECT_H
#define MOON_ENTITIES_SYMBOLS_OBJECT_H

#include <cstddef>
#include <string_view>

#include <transformationals/objects.h>
#include <implementations/symbolsObject.h>

namespace moon::entities {

// A line of symbols laid over the frame (see workflows::SymbolsGraphics): the digits, x as a times sign,
// a minus and a space. They are drawn with round strokes in the local XY plane facing +Z, centred at the
// origin, and are not lit by the scene: the strokes are shaded as tubes lit from the upper left. The scene
// closer to the camera hides them.
class SymbolsObject : public transformational::Object {
private:
    implementations::SymbolsObject m_object;

public:
    interfaces::Object* object() override { return &m_object; }

    SymbolsObject();

    SymbolsObject(const SymbolsObject&) = delete;
    SymbolsObject& operator=(const SymbolsObject&) = delete;

    SymbolsObject(SymbolsObject&&) = delete;
    SymbolsObject& operator=(SymbolsObject&&) = delete;

    // of a line of so many symbols of the given height
    static float width(size_t count, float height);

    bool isEnable() const;

    SymbolsObject& setEnable(const bool enable);
    // Other characters are drawn as spaces, the ones past implementations::SymbolsObject::capacity are left out
    SymbolsObject& setText(std::string_view text);
    // A zero height hides the line
    SymbolsObject& setSize(const float height, const float stroke);
    SymbolsObject& setColor(const math::vec4& color);
    // Glows along the middles of the strokes
    SymbolsObject& setBloom(const math::vec4& color);
    // Of the highlight on the strokes
    SymbolsObject& setSurface(const float metallic, const float roughness);
    // The share of the bloom colour painted on the strokes, the rest glows (as PrimitiveMaterial::glowPaint)
    SymbolsObject& setGlowPaint(const float share);
};

} // moon::entities

#endif // MOON_ENTITIES_SYMBOLS_OBJECT_H
