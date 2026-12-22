#include "ekf_loc/types.hpp"
#include <vector>
#include <Eigen/Dense>

namespace ekf_loc
{
    ekf_loc::Measurement measure(const ekf_loc::Pose& p, const ekf_loc::Landmark& l);
    std::vector<ekf_loc::Landmark> visible(const ekf_loc::Pose& p, const std::vector<ekf_loc::Landmark>& map, double max_range);
    Eigen::Matrix<double, 2, 3> jacobian(const ekf_loc::Pose& p, const ekf_loc::Landmark& l);
} // namespace ekf_loc
