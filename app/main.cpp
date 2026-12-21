#include <iostream>
#include <vector>
#include "ekf_loc/map_loader.hpp"

int main() {
    try {
        std::vector<ekf_loc::Landmark> landmarks = ekf_loc::load_landmarks("data/input.csv");
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
