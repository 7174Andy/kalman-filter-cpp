#include "ekf_loc/sensor_model.hpp"
#include "ekf_loc/types.hpp"
#include "ekf_loc/angle.hpp"
#include <vector>
#include <cmath>
#include <Eigen/Dense>

namespace ekf_loc
{
    ekf_loc::Measurement measure(const ekf_loc::Pose& p, const ekf_loc::Landmark& l) {
        double dx = l.x - p.x;
        double dy = l.y - p.y;
        double range = std::sqrt(std::pow(dx, 2) + std::pow(dy, 2));
        double bearing = ekf_loc::wrap_angle(std::atan2(dy, dx) - p.theta);

        return ekf_loc::Measurement{l.id, range, bearing};
    }

    std::vector<ekf_loc::Landmark> visible(const ekf_loc::Pose& p, const std::vector<ekf_loc::Landmark>& map, double max_range) {
        std::vector<ekf_loc::Landmark> result;
        for(const auto& landmark : map) {
            if (measure(p, landmark).range <= max_range) {
                result.push_back(landmark);
            }
        }

        return result;
    }

    Eigen::Matrix<double, 2, 3> jacobian(const ekf_loc::Pose& p, const ekf_loc::Landmark& l) {
        double dx = l.x - p.x;
        double dy = l.y - p.y;
        double q = dx*dx + dy*dy;
        double r = std::sqrt(q);

        Eigen::Matrix<double,2,3> h;
        h << -dx / r, -dy / r, 0,
              dy / q, -dx / q, -1;
        return h;
    }
} // namespace ekf_loc
