#include "ekf_loc/map_loader.hpp"
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <format>
#include "ekf_loc/types.hpp"


namespace ekf_loc
{
    std::vector<ekf_loc::Landmark> load_landmarks(const std::string& path) {
        std::ifstream file(path);

        std::vector<ekf_loc::Landmark> result;

        if (!file.is_open()) {
            throw std::runtime_error("Could not open file.");
        }

        std::string line;
        int count = 0;
        int line_number = 0;
        while(std::getline(file, line)) {
            line_number++;

            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            if (line  == "id,x,y") {
                continue;
            }
            
            if (line.empty()) {
                continue;
            }

            std::stringstream ss(line);
            std::vector<std::string> data;
            std::string cell;
            
            // split by commas
            while (std::getline(ss, cell, ',')) {
                if (cell.empty()) {
                    throw std::runtime_error(std::format("CSV contains empty data at line {}.", line_number));
                }
                data.push_back(cell);
            }

            // Preserve empty last cell if line ended with a trailing comma
            if (!line.empty() && line.back() == ',') {
                data.push_back("");
            }

            if (data.size() != 3) {
                throw std::runtime_error(std::format("CSV is corrupted: The row contains more than or less than 3 components at line {}.", line_number));
            } 
            
            try {
                for (const auto& datum : data) {
                    // for each element check whether it is not double or integer
                    size_t pos = 0;
                    std::stod(datum, &pos);
                    if (pos != datum.length()) {
                        throw std::runtime_error(std::format("CSV contains bad data at file {} on line {}.", path, line_number));
                    }
                }

                size_t pos_1 = 0;
                std::stoi(data[0], &pos_1);
                if (pos_1 != data[0].length()) {
                    throw std::runtime_error(std::format("CSV contains bad data at file {} on line {}.", path, line_number));
                }
                
                ekf_loc::Landmark landmark{std::stoi(data[0]), std::stod(data[1]), std::stod(data[2])};
                result.push_back(landmark);
                count++;
            }
            catch (const std::exception& e) {
                throw std::runtime_error(std::format("CSV contains string in the data at line {}.", line_number));
            }
            
        }

        file.close();

        std::cout << "Processed " << count << " lines.\n";
        return result;
    }
} // ekf_loc 
