#ifndef MOON_ENTITIES_PRIMITIVE_OBJECT_H
#define MOON_ENTITIES_PRIMITIVE_OBJECT_H

#include <optional>

#include <transformationals/objects.h>
#include <implementations/primitiveObject.h>

namespace moon::entities {

class PrimitiveObject : public transformational::Object {
private:
    implementations::PrimitiveObject m_object;

public:
    interfaces::Object* object() override { return &m_object; }

    PrimitiveObject(interfaces::PrimitiveModel* model);

    PrimitiveObject(const PrimitiveObject&) = delete;
    PrimitiveObject& operator=(const PrimitiveObject&) = delete;

    PrimitiveObject(PrimitiveObject&&) = delete;
    PrimitiveObject& operator=(PrimitiveObject&&) = delete;

    bool isEnable() const;

    PrimitiveObject& setEnable(const bool enable);
    // Parameters of the shape, their meaning is defined by the model (see models/primitives.h)
    PrimitiveObject& setShape(const math::vec4& shape);
    // Objects sharing one material get different procedural surfaces for different seeds
    PrimitiveObject& setSeed(const float seed);
    // Turns the pattern around the local Z axis. With one seed and the angle equal to their rotation
    // coaxial objects look cut out of one piece.
    PrimitiveObject& setPatternAngle(const float angle);
    PrimitiveObject& setColor(std::optional<math::vec4> constant = std::nullopt, std::optional<math::vec4> factor = std::nullopt);
    PrimitiveObject& setBloom(const math::vec4& color);
};

} // moon::entities

#endif // MOON_ENTITIES_PRIMITIVE_OBJECT_H
