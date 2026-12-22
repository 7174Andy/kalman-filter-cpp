#pragma once
#include <random>
#include <vector>
#include "ekf_loc/config.hpp"
#include "ekf_loc/types.hpp"

namespace ekf_loc
{
    class Simulator {
        public:
            explicit Simulator(const ekf_loc::SimConfig& config);
            void step(const ekf_loc::Control& u);
            const ekf_loc::Pose& true_pose() const;
            ekf_loc::Control noisy_control(const ekf_loc::Control& u);
            std::vector<ekf_loc::Measurement> observe(const std::vector<ekf_loc::Landmark>& map);
        private:
            ekf_loc::Pose pose_;
            double dt_;
            double sigma_v_;
            double sigma_omega_;
            std::mt19937 rng_;
            std::normal_distribution<double> standard_normal_{0.0, 1.0};
            double max_range_;
            double sigma_range_;
            double sigma_bearing_;
    };
} // namespace ekf_loc
