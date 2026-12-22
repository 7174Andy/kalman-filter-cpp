cmake_minimum_required(VERSION 3.16)
project(kalman-filter-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(ekf_loc 
    src/angle.cpp
    src/map_loader.cpp
    src/motion_model.cpp
    src/simulator.cpp
    src/sensor_model.cpp
)
target_compile_features(ekf_loc PUBLIC cxx_std_20)
target_compile_options(ekf_loc PRIVATE -Wall -Wextra -Werror)
target_include_directories(ekf_loc PUBLIC include)

add_executable(app app/main.cpp)

target_link_libraries(app PRIVATE ekf_loc)

enable_testing()
add_subdirectory(tests)
