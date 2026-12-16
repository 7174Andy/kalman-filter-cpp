#include "ekf_loc/angle.hpp"
#include <numbers>

namespace ekf_loc {
    double wrap_angle(double angle) {
        while (angle >= std::numbers::pi) {
            angle -= 2.0 * std::numbers::pi;
        }

        while (angle < -std::numbers::pi) {
            angle += 2.0 * std::numbers::pi;
        }

        return angle;
    }
} // namespace ekf_loc