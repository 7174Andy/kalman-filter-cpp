#include "ekf_loc/ekf.hpp"
#include <Eigen/Dense>
#include <cmath>
#include "ekf_loc/types.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/angle.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/sensor_model.hpp"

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
          q_ = Eigen::Vector2d(config.sigma_range * config.sigma_range,
                               config.sigma_bearing * config.sigma_bearing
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

    void Ekf::update(const ekf_loc::Measurement& z, const ekf_loc::Landmark& l) {
        ekf_loc::Pose p = pose();
        ekf_loc::Measurement z_hat = ekf_loc::measure(p, l);
        Eigen::Matrix<double,2,3> h = ekf_loc::jacobian(p, l);

        Eigen::Vector2d y;
        y(0) = z.range - z_hat.range;
        y(1) = ekf_loc::wrap_angle(z.bearing - z_hat.bearing);

        Eigen::Matrix2d s = h * sigma_ * h.transpose() + q_;
        Eigen::Matrix<double,3,2> k = sigma_ * h.transpose() * s.inverse();

        mu_ += k*y;
        mu_(2) = wrap_angle(mu_(2));

        sigma_ = (Eigen::Matrix3d::Identity() - k * h) * sigma_;
        sigma_ = 0.5 * (sigma_ + sigma_.transpose());
    }
} // namespace ekf_loc
