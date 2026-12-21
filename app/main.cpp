#include <iostream>
#include <vector>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <iomanip>

#include "ekf_loc/map_loader.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/config.hpp"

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

        csvFile << "t,true_x,true_y,true_theta\n";
        
        // run the loop
        csvFile << std::fixed << std::setprecision(6);
        csvFile << "0," << config.start.x << ',' << config.start.y << ',' << config.start.theta << '\n';

        ekf_loc::Pose pose = config.start;
        const ekf_loc::Control control = ekf_loc::Control{config.v, config.omega};
        double time = 0.0;

        for (int i = 0; i < config.num_steps; i++) {
            pose = ekf_loc::move(pose, control, config.dt);
            time += config.dt;
            csvFile << time << ',' << pose.x << ',' << pose.y << ',' << pose.theta << '\n';
        }

        csvFile.close();
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
