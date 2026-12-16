find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(test_angle test_angle.cpp)
target_compile_options(test_angle PRIVATE -Wall -Wextra -Werror)
target_link_libraries(test_angle PRIVATE ekf_loc GTest::gtest_main)

gtest_discover_tests(test_angle)