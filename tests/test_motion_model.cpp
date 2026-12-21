#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "ekf_loc/motion_model.hpp"

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTol = 1e-9;

}  // namespace

// ---------------------------------------------------------------------------
// 1. Straight-line motion (omega = 0)
// ---------------------------------------------------------------------------

TEST(MotionModel, StraightLineAlongX) {
  const ekf_loc::Pose start{0.0, 0.0, 0.0};
  const ekf_loc::Control u{1.0, 0.0};
  const auto p = ekf_loc::move(start, u, 1.0);

  EXPECT_NEAR(p.x, 1.0, kTol);
  EXPECT_NEAR(p.y, 0.0, kTol);
  EXPECT_NEAR(p.theta, 0.0, kTol);
}

TEST(MotionModel, StraightLineFacingNorth) {
  const ekf_loc::Pose start{0.0, 0.0, kPi / 2};
  const ekf_loc::Control u{2.0, 0.0};
  const auto p = ekf_loc::move(start, u, 0.5);

  EXPECT_NEAR(p.x, 0.0, kTol);
  EXPECT_NEAR(p.y, 1.0, kTol);
  EXPECT_NEAR(p.theta, kPi / 2, kTol);
}

TEST(MotionModel, StraightLineDiagonal) {
  const ekf_loc::Pose start{0.0, 0.0, kPi / 4};
  const ekf_loc::Control u{std::sqrt(2.0), 0.0};
  const auto p = ekf_loc::move(start, u, 1.0);

  EXPECT_NEAR(p.x, 1.0, kTol);
  EXPECT_NEAR(p.y, 1.0, kTol);
}

TEST(MotionModel, MovesFromCurrentPosition) {
  const ekf_loc::Pose start{3.0, -2.0, 0.0};
  const ekf_loc::Control u{1.0, 0.0};
  const auto p = ekf_loc::move(start, u, 1.0);

  EXPECT_NEAR(p.x, 4.0, kTol);
  EXPECT_NEAR(p.y, -2.0, kTol);
}

TEST(MotionModel, NegativeVelocityDrivesBackward) {
  const ekf_loc::Pose start{0.0, 0.0, 0.0};
  const ekf_loc::Control u{-1.0, 0.0};
  const auto p = ekf_loc::move(start, u, 2.0);

  EXPECT_NEAR(p.x, -2.0, kTol);
  EXPECT_NEAR(p.y, 0.0, kTol);
}

// ---------------------------------------------------------------------------
// 2. Rotation and no-motion cases
// ---------------------------------------------------------------------------

TEST(MotionModel, TurnInPlace) {
  const ekf_loc::Pose start{5.0, 7.0, 0.0};
  const ekf_loc::Control u{0.0, 1.0};
  const auto p = ekf_loc::move(start, u, 0.5);

  EXPECT_NEAR(p.x, 5.0, kTol);
  EXPECT_NEAR(p.y, 7.0, kTol);
  EXPECT_NEAR(p.theta, 0.5, kTol);
}

TEST(MotionModel, ZeroTimeStepLeavesPoseUnchanged) {
  const ekf_loc::Pose start{1.0, 2.0, 0.3};
  const ekf_loc::Control u{5.0, 2.0};
  const auto p = ekf_loc::move(start, u, 0.0);

  EXPECT_NEAR(p.x, 1.0, kTol);
  EXPECT_NEAR(p.y, 2.0, kTol);
  EXPECT_NEAR(p.theta, 0.3, kTol);
}

TEST(MotionModel, ZeroControlLeavesPoseUnchanged) {
  const ekf_loc::Pose start{1.0, 2.0, 0.3};
  const ekf_loc::Control u{0.0, 0.0};
  const auto p = ekf_loc::move(start, u, 0.1);

  EXPECT_NEAR(p.x, 1.0, kTol);
  EXPECT_NEAR(p.y, 2.0, kTol);
  EXPECT_NEAR(p.theta, 0.3, kTol);
}

// The model moves along the heading at the START of the step, then turns.
// Moving 1 m while turning 90 degrees should end at (1, 0) facing north.
TEST(MotionModel, UsesHeadingFromStartOfStep) {
  const ekf_loc::Pose start{0.0, 0.0, 0.0};
  const ekf_loc::Control u{1.0, kPi / 2};
  const auto p = ekf_loc::move(start, u, 1.0);

  EXPECT_NEAR(p.x, 1.0, kTol);
  EXPECT_NEAR(p.y, 0.0, kTol);
  EXPECT_NEAR(p.theta, kPi / 2, kTol);
}

// ---------------------------------------------------------------------------
// 3. Heading wrapping
// ---------------------------------------------------------------------------

TEST(MotionModel, HeadingWrapsPastPi) {
  const ekf_loc::Pose start{0.0, 0.0, 3.0};
  const ekf_loc::Control u{0.0, 1.0};
  const auto p = ekf_loc::move(start, u, 0.5);  // 3.5 rad -> 3.5 - 2*pi

  EXPECT_NEAR(p.theta, 3.5 - 2 * kPi, kTol);
}

TEST(MotionModel, HeadingWrapsPastMinusPi) {
  const ekf_loc::Pose start{0.0, 0.0, -3.0};
  const ekf_loc::Control u{0.0, -1.0};
  const auto p = ekf_loc::move(start, u, 0.5);  // -3.5 rad -> -3.5 + 2*pi

  EXPECT_NEAR(p.theta, -3.5 + 2 * kPi, kTol);
}

TEST(MotionModel, HeadingStaysInRangeOverManySteps) {
  ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Control u{1.0, 1.0};
  for (int k = 0; k < 10000; ++k) {
    p = ekf_loc::move(p, u, 0.1);
    ASSERT_GE(p.theta, -kPi) << "step " << k;
    ASSERT_LT(p.theta, kPi) << "step " << k;
  }
}

// ---------------------------------------------------------------------------
// 4. The default scenario: a 10 m radius circle around the origin
// ---------------------------------------------------------------------------

// v / omega = 1.0 / 0.1 = 10 m radius. One lap takes 2*pi / 0.1 s = ~628 steps.
// This step-by-step update is not exact on a circle, so allow a small error.
TEST(MotionModel, FullCircleReturnsNearStart) {
  const ekf_loc::Pose start{10.0, 0.0, kPi / 2};
  const ekf_loc::Control u{1.0, 0.1};
  ekf_loc::Pose p = start;
  for (int k = 0; k < 628; ++k) {
    p = ekf_loc::move(p, u, 0.1);
  }

  EXPECT_LT(std::hypot(p.x - start.x, p.y - start.y), 0.1);
}

TEST(MotionModel, CircleRadiusStaysNearTen) {
  ekf_loc::Pose p{10.0, 0.0, kPi / 2};
  const ekf_loc::Control u{1.0, 0.1};
  for (int k = 0; k < 600; ++k) {
    p = ekf_loc::move(p, u, 0.1);
    const double r = std::hypot(p.x, p.y);
    ASSERT_NEAR(r, 10.0, 0.1) << "step " << k;
  }
}
