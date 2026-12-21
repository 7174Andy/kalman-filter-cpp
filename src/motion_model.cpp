#include <cmath>
#include <numbers>
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/angle.hpp"
#include "ekf_loc/types.hpp"

namespace ekf_loc
{
    ekf_loc::Pose move(const ekf_loc::Pose& p, const ekf_loc::Control& u, double dt) {
        double new_x = p.x + (u.v * std::cos(p.theta))*dt;
        double new_y = p.y + (u.v * std::sin(p.theta))*dt;
        double new_theta = ekf_loc::wrap_angle(p.theta + u.omega * dt);


        ekf_loc::Pose result = {new_x, new_y, new_theta};
        return result;
    }
} // namespace ekf_loc
