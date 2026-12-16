#include <gtest/gtest.h>
#include <stdexcept>
#include <numbers>
#include "ekf_loc/angle.hpp"

TEST(WrapAngle, WrapAngleTest) {
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(-std::numbers::pi), -std::numbers::pi);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(std::numbers::pi), -std::numbers::pi);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(3 * std::numbers::pi), -std::numbers::pi);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(-3 * std::numbers::pi), -std::numbers::pi);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(0.0), 0.0);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(std::numbers::pi / 2), std::numbers::pi / 2);
    EXPECT_DOUBLE_EQ(ekf_loc::wrap_angle(-std::numbers::pi / 2), -std::numbers::pi / 2);
}