#include "ekf_loc/simulator.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/motion_model.hpp"
#include <random>

namespace ekf_loc
{
    Simulator::Simulator(const ekf_loc::SimConfig& config) 
        : pose_(config.start),
          dt_(config.dt),
          sigma_v_(config.sigma_v),
          sigma_omega_(config.sigma_omega),
          rng_(config.seed)
        {}

    void Simulator::step(const ekf_loc::Control& u) {
        pose_ = ekf_loc::move(pose_, u, dt_);
    }

    const ekf_loc::Pose& Simulator::true_pose() const {
        return pose_;
    }

    ekf_loc::Control Simulator::noisy_control(const Control& u) {
        ekf_loc::Control noisy = u;
        noisy.v += sigma_v_ * standard_normal_(rng_);
        noisy.omega += sigma_omega_ * standard_normal_(rng_);
        return noisy;
    }
} // namespace ekf_loc
