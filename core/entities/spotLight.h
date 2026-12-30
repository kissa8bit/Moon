#ifndef MOON_ENTITIES_SPOT_LIGHT_H
#define MOON_ENTITIES_SPOT_LIGHT_H

#include <vector>
#include <list>

#include <transformationals/lights.h>
#include <transformationals/group.h>

#include <implementations/spotLight.h>

#include <math/linearAlgebra.h>

namespace moon::entities {

class SpotLight : public transformational::Light {
private:
    static constexpr float kNear = 0.1f;
    float m_fov{ math::radians(90.0f) };
    float m_aspect{ 1.0f };
    float m_far{ 20.0f };
    implementations::SpotLight m_light;

    void setTransformation(const math::mat4& transformation) override { m_light.setTransformation(transformation); }

public:
    interfaces::Light* light() override { return dynamic_cast<interfaces::Light*>(&m_light); }
    struct Coloring
    {
        math::vec4 uniformColor{ 0.0f };
        std::filesystem::path texturePath{};

        Coloring(const math::vec4& uniformColor) : uniformColor(uniformColor) {}
        Coloring(const std::filesystem::path& texturePath) : texturePath(texturePath) {}
    };

    struct Props
    {
        bool enableShadow{ true };
        interfaces::Scattering scattering{ interfaces::Scattering::off };
        float drop{ 1.0f };
        float power{ 10.0f };
        float innerFraction{ 1.0f };
        float exponent{ 4.0f };
        float fov{ math::radians(90.0f) };
        float aspect{ 1.0f };
        float farPlane{ 20.0f };
    };

    SpotLight(const Coloring& coloring) : SpotLight(coloring, Props{}) {}
    SpotLight(const Coloring& coloring, const Props& props, implementations::SpotLight::Type type = implementations::SpotLight::Type::circle);
    ~SpotLight() override = default;

    SpotLight(const SpotLight&) = delete;
    SpotLight& operator=(const SpotLight&) = delete;

    SpotLight(SpotLight&&) = delete;
    SpotLight& operator=(SpotLight&&) = delete;

    SpotLight& setColor(const math::vec4& color);
    SpotLight& setDrop(const float& drop);
    SpotLight& setPower(const float& power);
    SpotLight& setInnerFraction(const float& innerFraction);
    SpotLight& setExponent(const float& exponent);
    SpotLight& setEnableShadow(bool enable);
    SpotLight& setScattering(interfaces::Scattering scattering);
    SpotLight& setFov(float fov);
    SpotLight& setAspect(float aspect);
    SpotLight& setFar(float far);
    SpotLight& setProjectionMatrix(const math::mat4& projection);

    math::vec4 getColor();
    float getDrop();
    float getPower();
    float getInnerFraction();
    float getExponent();
    bool getEnableShadow();
    interfaces::Scattering getScattering();
    float getFov() const;
    float getAspect() const;
    float getFar() const;
};

class IsotropicLight : public transformational::Group {
private:
    std::list<SpotLight> lights;

public:
    struct Props
    {
        math::vec4 color{ 0.0f };
        float radius{ 100.0f };
        bool enableShadow{ true };
        interfaces::Scattering scattering{ interfaces::Scattering::off };
        float drop{ 1.0f };
        float power{ 10.0f };
        float innerFraction{ 1.0f };
        float exponent{ 4.0f };
    };

    IsotropicLight() : IsotropicLight(Props{}) {}
    IsotropicLight(const Props& props);
    ~IsotropicLight() = default;

    IsotropicLight& setColor(const math::vec4& color);
    IsotropicLight& setDrop(const float& drop);
    IsotropicLight& setPower(const float& power);
    IsotropicLight& setInnerFraction(const float& innerFraction);
    IsotropicLight& setExponent(const float& exponent);
    IsotropicLight& setEnableShadow(bool enable);
    IsotropicLight& setScattering(interfaces::Scattering scattering);
    IsotropicLight& setProjectionMatrix(const math::mat4& projection);

    math::vec4 getColor();
    float getDrop();
    float getPower();
    float getInnerFraction();
    float getExponent();
    bool getEnableShadow();
    interfaces::Scattering getScattering();

    std::vector<interfaces::Light*> getLights();
};

} // moon::entities

#endif // MOON_ENTITIES_SPOT_LIGHT_H
