#include "ekf_loc/ekf.hpp"
#include <Eigen/Dense>
#include <cmath>
#include "ekf_loc/types.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/motion_model.hpp"

namespace ekf_loc
{
    Ekf::Ekf(const ekf_loc::SimConfig& config)
        : mu_(config.start.x, config.start.y, config.start.theta)
    {
          sigma_ = Eigen::Vector3d(config.initial_sigma_x * config.initial_sigma_x,
                                   config.initial_sigma_y * config.initial_sigma_y,
                                   config.initial_sigma_theta * config.initial_sigma_theta
                    ).asDiagonal();
          m_ = Eigen::Vector2d(config.sigma_v * config.sigma_v,
                               config.sigma_omega * config.sigma_omega
                            ).asDiagonal();
    }

    void Ekf::predict(const ekf_loc::Control& u, double dt) {
        ekf_loc::Pose p = pose();
        const Eigen::Matrix3d g = ekf_loc::jacobian_state(p, u, dt);
        const Eigen::Matrix<double, 3, 2> v = ekf_loc::jacobian_control(p, u, dt);

        p = ekf_loc::move(p, u, dt);
        mu_ << p.x, p.y, p.theta;
        sigma_ = g * sigma_ * g.transpose() + v * m_ * v.transpose();
    }

    ekf_loc::Pose Ekf::pose() const {
        ekf_loc::Pose p{mu_.x(), mu_.y(), mu_.z()};
        return p;
    }

    const Eigen::Matrix3d& Ekf::covariance() const {
        return sigma_;
    }
} // namespace ekf_loc
