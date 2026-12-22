#include "ekf_loc/types.hpp"
#include <Eigen/Dense>

namespace ekf_loc
{
    ekf_loc::Pose move(const ekf_loc::Pose& p, const ekf_loc::Control& u, double dt);
    Eigen::Matrix3d jacobian_state(const ekf_loc::Pose& p, const ekf_loc::Control& u, double dt);
    Eigen::Matrix<double, 3, 2> jacobian_control(const ekf_loc::Pose& p, const ekf_loc::Control& /*u*/, double dt);
} // namespace ekf_loc

