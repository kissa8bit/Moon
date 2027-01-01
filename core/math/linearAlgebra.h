#ifndef LINEAR_ALGEBRA_H
#define LINEAR_ALGEBRA_H

#include "vector.h"
#include "matrix.h"
#include "quaternion.h"
#include "dualQuaternion.h"

namespace moon::math {

template<typename type> type radians(const type& angle) {
    return type(M_PI) * angle / type(180);
}

template<typename type>
struct BoundingBox {
    alignas(16) math::Vector<type, 4> min{ std::numeric_limits<type>::max(), std::numeric_limits<type>::max(), std::numeric_limits<type>::max(), 1.0f };
    alignas(16) math::Vector<type, 4> max{ std::numeric_limits<type>::lowest(), std::numeric_limits<type>::lowest(), std::numeric_limits<type>::lowest(), -1.0f };

    BoundingBox() = default;
    BoundingBox(const math::Vector<type, 4>& min, const math::Vector<type, 4>& max) : min(min), max(max) {};

    bool empty() const { return min[0] > max[0]; }

    void add(const math::Vector<type, 4>& point) { add({ point, point }); }
    void add(const BoundingBox& other) {
        min = math::min(min, other.min);
        max = math::max(max, other.max);
    }
};

// around the box the matrix moves
template<typename type>
BoundingBox<type> transformed(const BaseMatrix<type, 4, 4>& matrix, const BoundingBox<type>& box) {
    BoundingBox<type> result;
    if (box.empty()) return result;
    for (const auto& x : { box.min[0], box.max[0] })
    for (const auto& y : { box.min[1], box.max[1] })
    for (const auto& z : { box.min[2], box.max[2] }) result.add(matrix * Vector<type, 4>(x, y, z, type(1)));
    return result;
}

using vec2 = Vector<float, 2>;
using vec3 = Vector<float, 3>;
using vec4 = Vector<float, 4>;

using vec2d = Vector<double, 2>;
using vec3d = Vector<double, 3>;
using vec4d = Vector<double, 4>;

using vec2u = Vector<uint32_t, 2>;
using vec3u = Vector<uint32_t, 3>;
using vec4u = Vector<uint32_t, 4>;

using mat2 = Matrix<float, 2, 2>;
using mat3 = Matrix<float, 3, 3>;
using mat4 = Matrix<float, 4, 4>;

using mat2d = Matrix<double, 2, 2>;
using mat3d = Matrix<double, 3, 3>;
using mat4d = Matrix<double, 4, 4>;

using quat = Quaternion<float>;
using quatd = Quaternion<double>;

using box = BoundingBox<float>;
using boxd = BoundingBox<double>;

struct Frustum {
    math::vec4 planes[6];  // (nx, ny, nz, d) each, inside condition: dot >= 0

    static Frustum fromViewProj(const math::mat4& vp) {
        // vp is view_cpp * proj_cpp = VP_math^T (row-major, pre-transposed for GLSL)
        // Rows of VP_math = columns of vp
        auto col = [&](int j) -> math::vec4 {
            return { vp[0][j], vp[1][j], vp[2][j], vp[3][j] };
        };
        const math::vec4 c0 = col(0), c1 = col(1), c2 = col(2), c3 = col(3);
        Frustum f;
        f.planes[0] = c0 + c3;  // Left
        f.planes[1] = c3 - c0;  // Right
        f.planes[2] = c1 + c3;  // Bottom
        f.planes[3] = c3 - c1;  // Top
        f.planes[4] = c2;        // Near (Vulkan depth [0,1])
        f.planes[5] = c3 - c2;  // Far
        return f;
    }

    bool isVisible(const math::box& worldBB) const {
        if (worldBB.empty()) return true;  // empty BB = always visible
        for (const auto& p : planes) {
            const float px = (p[0] >= 0.0f) ? worldBB.max[0] : worldBB.min[0];
            const float py = (p[1] >= 0.0f) ? worldBB.max[1] : worldBB.min[1];
            const float pz = (p[2] >= 0.0f) ? worldBB.max[2] : worldBB.min[2];
            if (p[0]*px + p[1]*py + p[2]*pz + p[3] < 0.0f) return false;
        }
        return true;
    }
};

}

#endif // !LINEAR_ALGEBRA_H