#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/angle.hpp"
#include "ekf_loc/motion_model.hpp"

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTol = 1e-9;

// Finite-difference step and tolerance for the Jacobian checks.
constexpr double kStep = 1e-6;
constexpr double kJacTol = 1e-6;

// Difference between two poses as a vector, with the heading difference wrapped
// so that a nudge across +/-pi does not look like a 2*pi jump.
Eigen::Vector3d pose_diff(const ekf_loc::Pose& a, const ekf_loc::Pose& b) {
  return {a.x - b.x, a.y - b.y, ekf_loc::wrap_angle(a.theta - b.theta)};
}

// Numerical G: nudge x, y, theta one at a time (central differences).
Eigen::Matrix3d numeric_jacobian_state(const ekf_loc::Pose& p, const ekf_loc::Control& u,
                                       double dt) {
  Eigen::Matrix3d g;
  for (int col = 0; col < 3; ++col) {
    ekf_loc::Pose plus = p;
    ekf_loc::Pose minus = p;
    if (col == 0) { plus.x += kStep; minus.x -= kStep; }
    if (col == 1) { plus.y += kStep; minus.y -= kStep; }
    if (col == 2) { plus.theta += kStep; minus.theta -= kStep; }
    g.col(col) = pose_diff(ekf_loc::move(plus, u, dt), ekf_loc::move(minus, u, dt)) /
                 (2.0 * kStep);
  }
  return g;
}

// Numerical V: nudge v and omega one at a time (central differences).
Eigen::Matrix<double, 3, 2> numeric_jacobian_control(const ekf_loc::Pose& p,
                                                     const ekf_loc::Control& u, double dt) {
  Eigen::Matrix<double, 3, 2> v;
  for (int col = 0; col < 2; ++col) {
    ekf_loc::Control plus = u;
    ekf_loc::Control minus = u;
    if (col == 0) { plus.v += kStep; minus.v -= kStep; }
    if (col == 1) { plus.omega += kStep; minus.omega -= kStep; }
    v.col(col) = pose_diff(ekf_loc::move(p, plus, dt), ekf_loc::move(p, minus, dt)) /
                 (2.0 * kStep);
  }
  return v;
}

struct Case {
  ekf_loc::Pose pose;
  ekf_loc::Control control;
  double dt;
};

// A spread of poses and controls, including headings near +/-pi.
std::vector<Case> jacobian_cases() {
  return {
      {{0.0, 0.0, 0.0}, {1.0, 0.1}, 0.1},
      {{10.0, 0.0, kPi / 2}, {1.0, 0.1}, 0.1},  // default start
      {{-3.0, 4.0, 2.5}, {2.0, -0.5}, 0.2},
      {{5.0, -7.0, -1.2}, {0.3, 1.5}, 0.05},
      {{1.0, 1.0, kPi - 1e-4}, {1.0, 0.3}, 0.1},   // just below +pi
      {{1.0, 1.0, -kPi + 1e-4}, {1.0, -0.3}, 0.1}, // just above -pi
      {{0.0, 0.0, 0.7}, {-1.0, 0.2}, 0.1},         // driving backward
      {{2.0, 3.0, 1.0}, {1.0, 0.1}, 1.0},          // large time step
  };
}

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

// ---------------------------------------------------------------------------
// 5. Jacobian with respect to the state (G)
// ---------------------------------------------------------------------------

TEST(JacobianState, MatchesFiniteDifferences) {
  for (const auto& c : jacobian_cases()) {
    const Eigen::Matrix3d analytic = ekf_loc::jacobian_state(c.pose, c.control, c.dt);
    const Eigen::Matrix3d numeric = numeric_jacobian_state(c.pose, c.control, c.dt);
    for (int r = 0; r < 3; ++r) {
      for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(analytic(r, k), numeric(r, k), kJacTol)
            << "entry (" << r << "," << k << ") at theta " << c.pose.theta;
      }
    }
  }
}

TEST(JacobianState, IsIdentityWhenNotMoving) {
  // With v = 0, the heading no longer affects the position.
  const Eigen::Matrix3d g = ekf_loc::jacobian_state({2.0, -1.0, 0.8}, {0.0, 0.5}, 0.1);
  EXPECT_TRUE(g.isApprox(Eigen::Matrix3d::Identity(), 1e-12)) << "G =\n" << g;
}

TEST(JacobianState, ExactValuesFacingEast) {
  // theta = 0: sin = 0, cos = 1, so only dy'/dtheta = v * dt is non-zero.
  const Eigen::Matrix3d g = ekf_loc::jacobian_state({0.0, 0.0, 0.0}, {2.0, 0.0}, 0.5);
  Eigen::Matrix3d expected = Eigen::Matrix3d::Identity();
  expected(1, 2) = 1.0;  // 2.0 * 0.5
  EXPECT_TRUE(g.isApprox(expected, 1e-12)) << "G =\n" << g;
}

TEST(JacobianState, ExactValuesFacingNorth) {
  // theta = pi/2: sin = 1, cos = 0, so only dx'/dtheta = -v * dt is non-zero.
  const Eigen::Matrix3d g = ekf_loc::jacobian_state({0.0, 0.0, kPi / 2}, {2.0, 0.0}, 0.5);
  EXPECT_NEAR(g(0, 2), -1.0, kTol);
  EXPECT_NEAR(g(1, 2), 0.0, kTol);
}

TEST(JacobianState, DoesNotDependOnPosition) {
  // Only the heading enters G; moving the robot elsewhere changes nothing.
  const ekf_loc::Control u{1.0, 0.1};
  const Eigen::Matrix3d a = ekf_loc::jacobian_state({0.0, 0.0, 0.6}, u, 0.1);
  const Eigen::Matrix3d b = ekf_loc::jacobian_state({50.0, -20.0, 0.6}, u, 0.1);
  EXPECT_TRUE(a.isApprox(b, 1e-12));
}

TEST(JacobianState, DoesNotDependOnOmega) {
  // Within one step, the turn rate only changes theta' by omega * dt, which
  // does not depend on the state, so G is the same for any omega.
  const ekf_loc::Pose p{1.0, 2.0, 0.4};
  const Eigen::Matrix3d a = ekf_loc::jacobian_state(p, {1.0, 0.0}, 0.1);
  const Eigen::Matrix3d b = ekf_loc::jacobian_state(p, {1.0, 2.0}, 0.1);
  EXPECT_TRUE(a.isApprox(b, 1e-12));
}

// ---------------------------------------------------------------------------
// 6. Jacobian with respect to the control (V)
// ---------------------------------------------------------------------------

TEST(JacobianControl, MatchesFiniteDifferences) {
  for (const auto& c : jacobian_cases()) {
    const Eigen::Matrix<double, 3, 2> analytic =
        ekf_loc::jacobian_control(c.pose, c.control, c.dt);
    const Eigen::Matrix<double, 3, 2> numeric =
        numeric_jacobian_control(c.pose, c.control, c.dt);
    for (int r = 0; r < 3; ++r) {
      for (int k = 0; k < 2; ++k) {
        EXPECT_NEAR(analytic(r, k), numeric(r, k), kJacTol)
            << "entry (" << r << "," << k << ") at theta " << c.pose.theta;
      }
    }
  }
}

TEST(JacobianControl, ExactValuesFacingEast) {
  const Eigen::Matrix<double, 3, 2> v =
      ekf_loc::jacobian_control({0.0, 0.0, 0.0}, {1.0, 0.1}, 0.5);
  Eigen::Matrix<double, 3, 2> expected;
  expected << 0.5, 0.0,
              0.0, 0.0,
              0.0, 0.5;
  EXPECT_TRUE(v.isApprox(expected, 1e-12)) << "V =\n" << v;
}

TEST(JacobianControl, TurnRateOnlyAffectsHeading) {
  const Eigen::Matrix<double, 3, 2> v =
      ekf_loc::jacobian_control({3.0, 4.0, 1.1}, {1.0, 0.1}, 0.2);
  EXPECT_NEAR(v(0, 1), 0.0, kTol);  // dx'/domega
  EXPECT_NEAR(v(1, 1), 0.0, kTol);  // dy'/domega
  EXPECT_NEAR(v(2, 1), 0.2, kTol);  // dtheta'/domega = dt
}

TEST(JacobianControl, SpeedPushesAlongHeading) {
  // The v column is dt times the unit vector of the heading, so its
  // position part has length dt and points along theta.
  const double theta = 2.3;
  const double dt = 0.1;
  const Eigen::Matrix<double, 3, 2> v =
      ekf_loc::jacobian_control({0.0, 0.0, theta}, {1.0, 0.1}, dt);
  EXPECT_NEAR(std::hypot(v(0, 0), v(1, 0)), dt, kTol);
  EXPECT_NEAR(std::atan2(v(1, 0), v(0, 0)), theta, kTol);
  EXPECT_NEAR(v(2, 0), 0.0, kTol);  // speed does not change heading
}

TEST(JacobianControl, DoesNotDependOnControl) {
  const ekf_loc::Pose p{1.0, 2.0, 0.4};
  const Eigen::Matrix<double, 3, 2> a = ekf_loc::jacobian_control(p, {1.0, 0.1}, 0.1);
  const Eigen::Matrix<double, 3, 2> b = ekf_loc::jacobian_control(p, {-3.0, 2.0}, 0.1);
  EXPECT_TRUE(a.isApprox(b, 1e-12));
}

TEST(JacobianControl, ZeroTimeStepGivesZero) {
  const Eigen::Matrix<double, 3, 2> v =
      ekf_loc::jacobian_control({1.0, 2.0, 0.4}, {1.0, 0.1}, 0.0);
  EXPECT_TRUE(v.isZero(1e-15)) << "V =\n" << v;
}
