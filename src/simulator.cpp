#include "ekf_loc/simulator.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/sensor_model.hpp"
#include "ekf_loc/angle.hpp"
#include "ekf_loc/types.hpp"
#include <random>
#include <vector>

namespace ekf_loc
{
    Simulator::Simulator(const ekf_loc::SimConfig& config) 
        : pose_(config.start),
          dt_(config.dt),
          sigma_v_(config.sigma_v),
          sigma_omega_(config.sigma_omega),
          rng_(config.seed),
          max_range_(config.max_range),
          sigma_range_(config.sigma_range),
          sigma_bearing_(config.sigma_bearing)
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

    std::vector<ekf_loc::Measurement> Simulator::observe(const std::vector<ekf_loc::Landmark>& map) {
        std::vector<ekf_loc::Measurement> result;
        std::vector<ekf_loc::Landmark> visible = ekf_loc::visible(pose_, map, max_range_);

        for(const auto& visible_l : visible) {
            ekf_loc::Measurement z = ekf_loc::measure(pose_, visible_l);
            z.range += standard_normal_(rng_) * sigma_range_;
            z.bearing = ekf_loc::wrap_angle(z.bearing + standard_normal_(rng_) *sigma_bearing_);
            result.push_back(z);
        }

        return result;
    }
} // namespace ekf_loc
