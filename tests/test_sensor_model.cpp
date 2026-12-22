#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/angle.hpp"
#include "ekf_loc/sensor_model.hpp"

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTol = 1e-9;

// True if two angles point the same way (handles pi vs -pi).
void expect_same_angle(double actual, double expected) {
  EXPECT_NEAR(std::cos(actual), std::cos(expected), kTol);
  EXPECT_NEAR(std::sin(actual), std::sin(expected), kTol);
}

std::vector<int> ids(const std::vector<ekf_loc::Landmark>& landmarks) {
  std::vector<int> out;
  for (const auto& l : landmarks) out.push_back(l.id);
  return out;
}

// Finite-difference step and tolerance for the Jacobian checks.
constexpr double kStep = 1e-6;
constexpr double kJacTol = 1e-6;

// Numerical H: nudge the robot's x, y, theta one at a time (central differences).
// The bearing difference is wrapped so a nudge across +/-pi is not a 2*pi jump.
Eigen::Matrix<double, 2, 3> numeric_jacobian(const ekf_loc::Pose& p,
                                             const ekf_loc::Landmark& l) {
  Eigen::Matrix<double, 2, 3> h;
  for (int col = 0; col < 3; ++col) {
    ekf_loc::Pose plus = p;
    ekf_loc::Pose minus = p;
    if (col == 0) { plus.x += kStep; minus.x -= kStep; }
    if (col == 1) { plus.y += kStep; minus.y -= kStep; }
    if (col == 2) { plus.theta += kStep; minus.theta -= kStep; }
    const auto zp = ekf_loc::measure(plus, l);
    const auto zm = ekf_loc::measure(minus, l);
    h(0, col) = (zp.range - zm.range) / (2.0 * kStep);
    h(1, col) = ekf_loc::wrap_angle(zp.bearing - zm.bearing) / (2.0 * kStep);
  }
  return h;
}

struct JacobianCase {
  ekf_loc::Pose pose;
  ekf_loc::Landmark landmark;
};

// A spread of poses and landmarks: ahead, left, right, behind, near and far.
std::vector<JacobianCase> jacobian_cases() {
  return {
      {{0.0, 0.0, 0.0}, {0, 5.0, 0.0}},           // straight ahead
      {{0.0, 0.0, 0.0}, {0, 0.0, 3.0}},           // to the left
      {{0.0, 0.0, 0.0}, {0, 3.0, 4.0}},           // 3-4-5
      {{10.0, 0.0, kPi / 2}, {0, 5.0, 0.5}},      // default start, landmark 0
      {{10.0, 0.0, kPi / 2}, {1, 13.0, 3.0}},     // default start, landmark 1
      {{-3.0, 4.0, 2.5}, {0, 1.0, -2.0}},
      {{0.0, 0.0, 0.0}, {0, -4.0, 0.001}},        // behind: bearing near +pi
      {{0.0, 0.0, 0.0}, {0, -4.0, -0.001}},       // behind: bearing near -pi
      {{2.0, 2.0, -1.0}, {0, 2.5, 2.2}},          // very close
      {{0.0, 0.0, 1.0}, {0, 30.0, -20.0}},        // far away
  };
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. measure: range
// ---------------------------------------------------------------------------

TEST(Measure, LandmarkStraightAhead) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Landmark l{7, 5.0, 0.0};
  const auto z = ekf_loc::measure(p, l);

  EXPECT_EQ(z.landmark_id, 7);
  EXPECT_NEAR(z.range, 5.0, kTol);
  EXPECT_NEAR(z.bearing, 0.0, kTol);
}

TEST(Measure, ThreeFourFiveTriangle) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Landmark l{0, 3.0, 4.0};
  const auto z = ekf_loc::measure(p, l);

  EXPECT_NEAR(z.range, 5.0, kTol);
  EXPECT_NEAR(z.bearing, std::atan2(4.0, 3.0), kTol);
}

TEST(Measure, RangeUsesRobotPosition) {
  const ekf_loc::Pose p{10.0, -2.0, 1.0};
  const ekf_loc::Landmark l{0, 13.0, 2.0};  // dx = 3, dy = 4
  EXPECT_NEAR(ekf_loc::measure(p, l).range, 5.0, kTol);
}

TEST(Measure, RangeDoesNotDependOnHeading) {
  const ekf_loc::Landmark l{0, 3.0, 4.0};
  for (double theta : {0.0, 0.5, kPi / 2, -2.0, 3.0}) {
    const ekf_loc::Pose p{0.0, 0.0, theta};
    EXPECT_NEAR(ekf_loc::measure(p, l).range, 5.0, kTol) << "theta " << theta;
  }
}

// ---------------------------------------------------------------------------
// 2. measure: bearing (relative to the robot's heading)
// ---------------------------------------------------------------------------

TEST(Measure, LandmarkToTheLeft) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Landmark l{0, 0.0, 3.0};
  EXPECT_NEAR(ekf_loc::measure(p, l).bearing, kPi / 2, kTol);
}

TEST(Measure, LandmarkToTheRight) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Landmark l{0, 0.0, -3.0};
  EXPECT_NEAR(ekf_loc::measure(p, l).bearing, -kPi / 2, kTol);
}

TEST(Measure, LandmarkDirectlyBehind) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const ekf_loc::Landmark l{0, -4.0, 0.0};
  const auto z = ekf_loc::measure(p, l);

  expect_same_angle(z.bearing, kPi);  // pi and -pi are the same direction
  EXPECT_GE(z.bearing, -kPi);
  EXPECT_LT(z.bearing, kPi);
}

TEST(Measure, BearingSubtractsHeading) {
  // Facing north (theta = pi/2), a landmark due north is straight ahead.
  const ekf_loc::Pose p{0.0, 0.0, kPi / 2};
  const ekf_loc::Landmark l{0, 0.0, 6.0};
  EXPECT_NEAR(ekf_loc::measure(p, l).bearing, 0.0, kTol);
}

TEST(Measure, SameLandmarkDifferentHeading) {
  // Landmark at (3, 4): ahead-left when facing east, ahead-right when facing north.
  const ekf_loc::Landmark l{0, 3.0, 4.0};
  const auto east = ekf_loc::measure({0.0, 0.0, 0.0}, l);
  const auto north = ekf_loc::measure({0.0, 0.0, kPi / 2}, l);

  EXPECT_NEAR(east.bearing, std::atan2(4.0, 3.0), kTol);
  EXPECT_NEAR(north.bearing, std::atan2(4.0, 3.0) - kPi / 2, kTol);
  EXPECT_GT(east.bearing, 0.0);   // left of heading
  EXPECT_LT(north.bearing, 0.0);  // right of heading
}

TEST(Measure, BearingIsWrapped) {
  // Facing almost west (theta = 3.0), a landmark slightly to the south-west:
  // atan2(...) - theta would fall below -pi without wrapping.
  const ekf_loc::Pose p{0.0, 0.0, 3.0};
  const ekf_loc::Landmark l{0, -5.0, -1.0};
  const auto z = ekf_loc::measure(p, l);

  expect_same_angle(z.bearing, std::atan2(-1.0, -5.0) - 3.0);
  EXPECT_GE(z.bearing, -kPi);
  EXPECT_LT(z.bearing, kPi);
}

TEST(Measure, BearingAlwaysInRange) {
  const ekf_loc::Landmark l{0, 1.0, 1.0};
  for (int i = 0; i < 360; ++i) {
    const double theta = -kPi + 2 * kPi * i / 360.0;
    const auto z = ekf_loc::measure({-2.0, 3.0, theta}, l);
    ASSERT_GE(z.bearing, -kPi) << "theta " << theta;
    ASSERT_LT(z.bearing, kPi) << "theta " << theta;
  }
}

TEST(Measure, TranslatingRobotAndLandmarkTogetherChangesNothing) {
  const auto a = ekf_loc::measure({0.0, 0.0, 0.7}, {0, 2.0, -1.0});
  const auto b = ekf_loc::measure({100.0, -50.0, 0.7}, {0, 102.0, -51.0});
  EXPECT_NEAR(a.range, b.range, kTol);
  EXPECT_NEAR(a.bearing, b.bearing, kTol);
}

// Reconstructing the landmark from the measurement must give it back.
TEST(Measure, MeasurementPointsBackToLandmark) {
  const ekf_loc::Pose p{10.0, 0.0, kPi / 2};
  const ekf_loc::Landmark l{2, 2.5, 6.0};
  const auto z = ekf_loc::measure(p, l);

  const double lx = p.x + z.range * std::cos(p.theta + z.bearing);
  const double ly = p.y + z.range * std::sin(p.theta + z.bearing);
  EXPECT_NEAR(lx, l.x, 1e-9);
  EXPECT_NEAR(ly, l.y, 1e-9);
}

// ---------------------------------------------------------------------------
// 3. visible
// ---------------------------------------------------------------------------

TEST(Visible, KeepsOnlyLandmarksInRange) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const std::vector<ekf_loc::Landmark> map = {
      {0, 3.0, 0.0},    // 3 m
      {1, 20.0, 0.0},   // 20 m
      {2, 0.0, -7.9},   // 7.9 m
      {3, -9.0, 0.0},   // 9 m
  };
  EXPECT_EQ(ids(ekf_loc::visible(p, map, 8.0)), (std::vector<int>{0, 2}));
}

TEST(Visible, BoundaryIsIncluded) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const std::vector<ekf_loc::Landmark> map = {{0, 8.0, 0.0}};  // exactly 8 m
  EXPECT_EQ(ekf_loc::visible(p, map, 8.0).size(), 1u);
}

TEST(Visible, SeesInEveryDirection) {
  // The sensor covers a full circle, not only what is in front.
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const std::vector<ekf_loc::Landmark> map = {
      {0, 2.0, 0.0}, {1, 0.0, 2.0}, {2, -2.0, 0.0}, {3, 0.0, -2.0}};
  EXPECT_EQ(ekf_loc::visible(p, map, 8.0).size(), 4u);
}

TEST(Visible, KeepsMapOrder) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const std::vector<ekf_loc::Landmark> map = {{9, 1.0, 0.0}, {4, 2.0, 0.0}, {6, 3.0, 0.0}};
  EXPECT_EQ(ids(ekf_loc::visible(p, map, 8.0)), (std::vector<int>{9, 4, 6}));
}

TEST(Visible, KeepsLandmarkValues) {
  const ekf_loc::Pose p{0.0, 0.0, 0.0};
  const std::vector<ekf_loc::Landmark> map = {{5, 1.5, -2.5}};
  const auto seen = ekf_loc::visible(p, map, 8.0);
  ASSERT_EQ(seen.size(), 1u);
  EXPECT_EQ(seen[0].id, 5);
  EXPECT_DOUBLE_EQ(seen[0].x, 1.5);
  EXPECT_DOUBLE_EQ(seen[0].y, -2.5);
}

TEST(Visible, EmptyMapGivesEmpty) {
  EXPECT_TRUE(ekf_loc::visible({0.0, 0.0, 0.0}, {}, 8.0).empty());
}

TEST(Visible, NothingInRangeGivesEmpty) {
  const std::vector<ekf_loc::Landmark> map = {{0, 50.0, 50.0}};
  EXPECT_TRUE(ekf_loc::visible({0.0, 0.0, 0.0}, map, 8.0).empty());
}

TEST(Visible, DependsOnRobotPosition) {
  const std::vector<ekf_loc::Landmark> map = {{0, 10.0, 0.0}};
  EXPECT_TRUE(ekf_loc::visible({0.0, 0.0, 0.0}, map, 8.0).empty());
  EXPECT_EQ(ekf_loc::visible({5.0, 0.0, 0.0}, map, 8.0).size(), 1u);
}

// The default scenario: at the start pose (10, 0, pi/2), only landmarks
// 0 (5.0 m away) and 1 (4.2 m) are within 8 m; 9 is just outside at 8.5 m.
TEST(Visible, DefaultMapAtStartPose) {
  const std::vector<ekf_loc::Landmark> map = {
      {0, 5.0, 0.5},   {1, 13.0, 3.0}, {2, 2.5, 6.0},  {3, -1.0, 12.5},
      {4, -9.0, 9.0},  {5, -5.5, -1.0}, {6, -12.0, -4.5}, {7, -2.0, -6.0},
      {8, 4.0, -12.5}, {9, 9.5, -8.5}};
  const ekf_loc::Pose start{10.0, 0.0, kPi / 2};
  EXPECT_EQ(ids(ekf_loc::visible(start, map, 8.0)), (std::vector<int>{0, 1}));
}

// ---------------------------------------------------------------------------
// 4. jacobian (H): finite differences
// ---------------------------------------------------------------------------

TEST(SensorJacobian, MatchesFiniteDifferences) {
  for (const auto& c : jacobian_cases()) {
    const Eigen::Matrix<double, 2, 3> analytic = ekf_loc::jacobian(c.pose, c.landmark);
    const Eigen::Matrix<double, 2, 3> numeric = numeric_jacobian(c.pose, c.landmark);
    for (int r = 0; r < 2; ++r) {
      for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(analytic(r, k), numeric(r, k), kJacTol)
            << "entry (" << r << "," << k << "), robot (" << c.pose.x << ", " << c.pose.y
            << ", " << c.pose.theta << "), landmark (" << c.landmark.x << ", "
            << c.landmark.y << ")";
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. jacobian (H): exact values
// ---------------------------------------------------------------------------

TEST(SensorJacobian, LandmarkStraightAhead) {
  // Robot at origin facing east, landmark at (5, 0): dx = 5, dy = 0, q = 25.
  // Range row:   (-dx/r, -dy/r, 0) = (-1, 0, 0)
  // Bearing row: (dy/q, -dx/q, -1) = (0, -0.2, -1)
  const auto h = ekf_loc::jacobian({0.0, 0.0, 0.0}, {0, 5.0, 0.0});
  Eigen::Matrix<double, 2, 3> expected;
  expected << -1.0, 0.0, 0.0,
               0.0, -0.2, -1.0;
  EXPECT_TRUE(h.isApprox(expected, 1e-12)) << "H =\n" << h;
}

TEST(SensorJacobian, LandmarkToTheLeft) {
  // Landmark at (0, 3): dx = 0, dy = 3, q = 9.
  // Range row:   (0, -1, 0)
  // Bearing row: (3/9, 0, -1)
  const auto h = ekf_loc::jacobian({0.0, 0.0, 0.0}, {0, 0.0, 3.0});
  Eigen::Matrix<double, 2, 3> expected;
  expected << 0.0, -1.0, 0.0,
              1.0 / 3.0, 0.0, -1.0;
  EXPECT_TRUE(h.isApprox(expected, 1e-12)) << "H =\n" << h;
}

// Stepping sideways (left) makes a landmark straight ahead appear to the right.
TEST(SensorJacobian, SidestepLeftMovesBearingRight) {
  const auto h = ekf_loc::jacobian({0.0, 0.0, 0.0}, {0, 5.0, 0.0});
  EXPECT_LT(h(1, 1), 0.0);            // d(bearing)/dy < 0
  EXPECT_NEAR(h(1, 0), 0.0, kTol);    // stepping forward: bearing unchanged
}

// ---------------------------------------------------------------------------
// 6. jacobian (H): structure
// ---------------------------------------------------------------------------

TEST(SensorJacobian, RangeRowIsMinusUnitVectorToLandmark) {
  for (const auto& c : jacobian_cases()) {
    const auto h = ekf_loc::jacobian(c.pose, c.landmark);
    const double dx = c.landmark.x - c.pose.x;
    const double dy = c.landmark.y - c.pose.y;
    const double r = std::hypot(dx, dy);
    EXPECT_NEAR(h(0, 0), -dx / r, kTol);
    EXPECT_NEAR(h(0, 1), -dy / r, kTol);
    EXPECT_NEAR(std::hypot(h(0, 0), h(0, 1)), 1.0, kTol);
  }
}

TEST(SensorJacobian, RangeDoesNotDependOnHeading) {
  for (const auto& c : jacobian_cases()) {
    EXPECT_NEAR(ekf_loc::jacobian(c.pose, c.landmark)(0, 2), 0.0, kTol);
  }
}

TEST(SensorJacobian, TurningShiftsBearingOneForOne) {
  for (const auto& c : jacobian_cases()) {
    EXPECT_NEAR(ekf_loc::jacobian(c.pose, c.landmark)(1, 2), -1.0, kTol);
  }
}

// The bearing row's position part is perpendicular to the range row and has
// length 1 / range: moving sideways changes the bearing, moving toward the
// landmark does not, and far landmarks react less.
TEST(SensorJacobian, BearingRowIsPerpendicularAndScalesWithDistance) {
  for (const auto& c : jacobian_cases()) {
    const auto h = ekf_loc::jacobian(c.pose, c.landmark);
    const double r = ekf_loc::measure(c.pose, c.landmark).range;
    const double dot = h(0, 0) * h(1, 0) + h(0, 1) * h(1, 1);
    EXPECT_NEAR(dot, 0.0, kTol);
    EXPECT_NEAR(std::hypot(h(1, 0), h(1, 1)), 1.0 / r, kTol);
  }
}

TEST(SensorJacobian, DoesNotDependOnHeading) {
  const ekf_loc::Landmark l{0, 3.0, 4.0};
  const auto a = ekf_loc::jacobian({1.0, -1.0, 0.0}, l);
  const auto b = ekf_loc::jacobian({1.0, -1.0, 2.7}, l);
  EXPECT_TRUE(a.isApprox(b, 1e-12));
}

TEST(SensorJacobian, TranslatingRobotAndLandmarkTogetherChangesNothing) {
  const auto a = ekf_loc::jacobian({0.0, 0.0, 0.7}, {0, 2.0, -1.0});
  const auto b = ekf_loc::jacobian({100.0, -50.0, 0.7}, {0, 102.0, -51.0});
  EXPECT_TRUE(a.isApprox(b, 1e-12));
}
