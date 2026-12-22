find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(unit_tests
    test_angle.cpp
    test_map_loader.cpp
    test_motion_model.cpp
    test_simulator.cpp
    test_sensor_model.cpp
    test_ekf.cpp
)
target_compile_options(unit_tests PRIVATE -Wall -Wextra -Werror)
target_link_libraries(unit_tests PRIVATE ekf_loc GTest::gtest_main)
gtest_discover_tests(unit_tests)
