#pragma once
#include <string>
#include <numbers>
#include "ekf_loc/types.hpp"

namespace ekf_loc
{
    struct SimConfig
    {
        double dt{0.1};
        int num_steps{600};
        double v{1.0};
        double omega{0.1};
        ekf_loc::Pose start{10.0, 0.0, std::numbers::pi / 2};
        double sigma_v{0.1};
        double sigma_omega{0.05};
        double sigma_range{0.1};
        double sigma_bearing{0.05};
        double max_range{8.0};
        unsigned int seed{42};
        std::string map_path{"data/landmarks.csv"};
        std::string output_path{"results/run.csv"};
        double initial_sigma_x{0.01};
        double initial_sigma_y{0.01};
        double initial_sigma_theta{0.01};
    };
    
} // namespace ekf_loc
