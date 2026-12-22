#pragma once
#include <Eigen/Dense>
#include "ekf_loc/types.hpp"
#include "ekf_loc/config.hpp"

namespace ekf_loc
{
    class Ekf {
        public:
            explicit Ekf(const ekf_loc::SimConfig& config);
            void predict(const ekf_loc::Control& u, double dt);
            ekf_loc::Pose pose() const;
            const Eigen::Matrix3d& covariance() const;
        private:
            Eigen::Vector3d mu_;    // mean estimate: (x, y, theta)
            Eigen::Matrix3d sigma_; // covariance
            Eigen::Matrix2d m_;    // control noise covariance
    };
} // namespace ekf_loc
