#include <iostream>
#include <vector>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <iomanip>

#include "ekf_loc/map_loader.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/simulator.hpp"

int main() {
    try {
        const ekf_loc::SimConfig config;
        std::vector<ekf_loc::Landmark> landmarks = ekf_loc::load_landmarks(config.map_path);
        std::cout << landmarks.size() << " landmarks loaded." << '\n';

        // create the parent folder
        std::string parent_path = std::filesystem::path(config.output_path).parent_path();
        std::filesystem::create_directories(parent_path);

        // open the csv file
        std::filesystem::path output = std::filesystem::path(config.output_path);
        std::ofstream csvFile(output);

        if (!csvFile.is_open()) {
            std::cerr << "Error: Could not open file at " << output << '\n';
            return 1;
        }

        csvFile << "t,true_x,true_y,true_theta,dr_x,dr_y,dr_theta,n_measurements\n";
        
        // run the loop
        csvFile << std::fixed << std::setprecision(6);
        
        ekf_loc::Pose dr_pose = config.start;
        ekf_loc::Simulator sim{config};
        const ekf_loc::Control control{config.v, config.omega};
        double time = 0.0;
        const auto measurements = sim.observe(landmarks);

        csvFile << "0," << config.start.x << ',' << config.start.y << ',' << config.start.theta << ',' << dr_pose.x << ',' << dr_pose.y << ',' << dr_pose.theta << ',' << measurements.size() << '\n';

        for (int i = 0; i < config.num_steps; i++) {
            sim.step(control);
            const auto measurements = sim.observe(landmarks);
            ekf_loc::Control noisy = sim.noisy_control(control);
            dr_pose = ekf_loc::move(dr_pose, noisy, config.dt);
            time += config.dt;
            csvFile << time << ',' << sim.true_pose().x << ',' << sim.true_pose().y << ',' << sim.true_pose().theta << ',' << dr_pose.x << ',' << dr_pose.y << ',' << dr_pose.theta << ',' << measurements.size() << '\n';
        }
        csvFile.close();
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
