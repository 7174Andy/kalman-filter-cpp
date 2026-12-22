#include <iostream>
#include <ostream>
#include <cstddef>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include "ekf_loc/map_loader.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/config.hpp"
#include "ekf_loc/simulator.hpp"
#include "ekf_loc/ekf.hpp"


std::ostream& operator<<(std::ostream& out, const ekf_loc::Pose& p) {
    return out << p.x << ',' << p.y << ',' << p.theta;
}


void write_covariance(std::ostream& out, const Eigen::Matrix3d& s) {
    out << s(0,0) << ',' << s(0,1) << ',' << s(0,2) << ','
        << s(1,1) << ',' << s(1,2) << ',' << s(2,2);
}


void write_row(std::ostream& out, double t, const ekf_loc::Pose& truth,
               const ekf_loc::Pose& dr, const ekf_loc::Ekf& ekf, std::size_t n_measurements) {
    out << t << ',' << truth << ',' << dr << ',' << ekf.pose() << ',';
    write_covariance(out, ekf.covariance());
    out << ',' << n_measurements << '\n';
}

const ekf_loc::Landmark& find_landmark(const std::vector<ekf_loc::Landmark>& map, int id) {
    for (const auto& landmark : map) {
        if (landmark.id == id) {
            return landmark;
        }
    }
    throw std::runtime_error("unknown landmark id " + std::to_string(id));
}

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

        csvFile << "t,true_x,true_y,true_theta,dr_x,dr_y,dr_theta,ekf_x,ekf_y,ekf_theta,P_xx,P_xy,P_xtheta,P_yy,P_ytheta,P_thetatheta,n_measurements\n";
        
        // run the loop
        csvFile << std::fixed << std::setprecision(10);
        
        ekf_loc::Pose dr_pose = config.start;
        ekf_loc::Simulator sim{config};
        ekf_loc::Ekf ekf{config};
        const ekf_loc::Control control{config.v, config.omega};
        double time = 0.0;
        const auto initial_measurements = sim.observe(landmarks);

        write_row(csvFile, 0.0, sim.true_pose(), dr_pose, ekf, initial_measurements.size());

        for (int i = 0; i < config.num_steps; i++) {
            sim.step(control);
            const auto measurements = sim.observe(landmarks);
            ekf_loc::Control noisy = sim.noisy_control(control);
            dr_pose = ekf_loc::move(dr_pose, noisy, config.dt);
            ekf.predict(noisy, config.dt);
            for (const auto& z : measurements) {
                ekf.update(z, find_landmark(landmarks, z.landmark_id));
            }
            time += config.dt;
            write_row(csvFile, time, sim.true_pose(), dr_pose, ekf, measurements.size());
        }
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
