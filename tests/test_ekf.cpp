#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/config.hpp"
#include "ekf_loc/ekf.hpp"
#include "ekf_loc/motion_model.hpp"

namespace {

constexpr double kPi = std::numbers::pi;

const ekf_loc::Pose kStart{10.0, 0.0, kPi / 2};

constexpr double kInitialSigma = 0.01;

Eigen::Matrix3d small_initial_covariance() {
  const double var = kInitialSigma * kInitialSigma;
  return Eigen::Vector3d(var, var, var).asDiagonal();
}

// A config with the given start pose, initial standard deviations and odometry noise.
ekf_loc::SimConfig make_config(const ekf_loc::Pose& start, double initial_sigma,
                               double sigma_v, double sigma_omega) {
  ekf_loc::SimConfig config;
  config.start = start;
  config.initial_sigma_x = initial_sigma;
  config.initial_sigma_y = initial_sigma;
  config.initial_sigma_theta = initial_sigma;
  config.sigma_v = sigma_v;
  config.sigma_omega = sigma_omega;
  return config;
}

double max_asymmetry(const Eigen::Matrix3d& m) {
  return (m - m.transpose()).cwiseAbs().maxCoeff();
}

// A fixed, varied sequence of controls (no randomness needed).
std::vector<ekf_loc::Control> control_sequence(int n) {
  std::vector<ekf_loc::Control> us;
  for (int k = 0; k < n; ++k) {
    us.push_back({1.0 + 0.2 * std::sin(0.1 * k), 0.1 + 0.05 * std::cos(0.07 * k)});
  }
  return us;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Construction
// ---------------------------------------------------------------------------

TEST(Ekf, StartsAtInitialPose) {
  const ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  EXPECT_DOUBLE_EQ(ekf.pose().x, kStart.x);
  EXPECT_DOUBLE_EQ(ekf.pose().y, kStart.y);
  EXPECT_DOUBLE_EQ(ekf.pose().theta, kStart.theta);
}

TEST(Ekf, StartsWithInitialCovariance) {
  const Eigen::Matrix3d p0 = small_initial_covariance();
  const ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  EXPECT_TRUE(ekf.covariance().isApprox(p0));
}

// ---------------------------------------------------------------------------
// 2. predict: the mean
// ---------------------------------------------------------------------------

TEST(EkfPredict, MeanMatchesMotionModel) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  const ekf_loc::Control u{1.0, 0.1};
  ekf.predict(u, 0.1);

  const auto expected = ekf_loc::move(kStart, u, 0.1);
  EXPECT_DOUBLE_EQ(ekf.pose().x, expected.x);
  EXPECT_DOUBLE_EQ(ekf.pose().y, expected.y);
  EXPECT_DOUBLE_EQ(ekf.pose().theta, expected.theta);
}

// Without update(), the EKF mean is exactly dead reckoning.
TEST(EkfPredict, MeanEqualsDeadReckoningOverManySteps) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  ekf_loc::Pose dr = kStart;
  for (const auto& u : control_sequence(600)) {
    ekf.predict(u, 0.1);
    dr = ekf_loc::move(dr, u, 0.1);
  }
  EXPECT_DOUBLE_EQ(ekf.pose().x, dr.x);
  EXPECT_DOUBLE_EQ(ekf.pose().y, dr.y);
  EXPECT_DOUBLE_EQ(ekf.pose().theta, dr.theta);
}

TEST(EkfPredict, HeadingStaysWrapped) {
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, 3.0}, kInitialSigma, 0.1, 0.05));
  for (int k = 0; k < 200; ++k) {
    ekf.predict({1.0, 1.0}, 0.1);
    ASSERT_GE(ekf.pose().theta, -kPi) << "step " << k;
    ASSERT_LT(ekf.pose().theta, kPi) << "step " << k;
  }
}

TEST(EkfPredict, ZeroTimeStepChangesNothing) {
  const Eigen::Matrix3d p0 = small_initial_covariance();
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  ekf.predict({1.0, 0.1}, 0.0);

  EXPECT_DOUBLE_EQ(ekf.pose().x, kStart.x);
  EXPECT_DOUBLE_EQ(ekf.pose().y, kStart.y);
  EXPECT_TRUE(ekf.covariance().isApprox(p0));
}

// ---------------------------------------------------------------------------
// 3. predict: the covariance formula
// ---------------------------------------------------------------------------

// From Sigma = 0, one predict gives exactly V M V^T.
TEST(EkfPredict, FromZeroCovarianceGivesVMVt) {
  const double sigma_v = 0.1;
  const double sigma_omega = 0.05;
  const ekf_loc::Control u{1.0, 0.1};
  const double dt = 0.1;

  ekf_loc::Ekf ekf(make_config(kStart, 0.0, sigma_v, sigma_omega));
  ekf.predict(u, dt);

  const Eigen::Matrix<double, 3, 2> v = ekf_loc::jacobian_control(kStart, u, dt);
  const Eigen::Matrix2d m =
      Eigen::Vector2d(sigma_v * sigma_v, sigma_omega * sigma_omega).asDiagonal();
  const Eigen::Matrix3d expected = v * m * v.transpose();

  EXPECT_LT((ekf.covariance() - expected).cwiseAbs().maxCoeff(), 1e-15)
      << "got\n" << ekf.covariance() << "\nexpected\n" << expected;
}

// Hand-computed numbers: catches using sigma instead of sigma^2 in M.
TEST(EkfPredict, NoiseUsesVarianceNotStandardDeviation) {
  // theta = 0, dt = 0.5: V = [[0.5, 0], [0, 0], [0, 0.5]]
  // M = diag(0.2^2, 0.4^2) = diag(0.04, 0.16)
  // V M V^T = diag(0.25 * 0.04, 0, 0.25 * 0.16) = diag(0.01, 0, 0.04)
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, 0.0}, 0.0, 0.2, 0.4));
  ekf.predict({1.0, 0.0}, 0.5);

  const Eigen::Matrix3d& p = ekf.covariance();
  EXPECT_NEAR(p(0, 0), 0.01, 1e-12);
  EXPECT_NEAR(p(1, 1), 0.0, 1e-12);
  EXPECT_NEAR(p(2, 2), 0.04, 1e-12);
  EXPECT_NEAR(p(0, 2), 0.0, 1e-12);
}

// Hand-computed numbers: catches a missing or wrong G Sigma G^T term.
TEST(EkfPredict, PropagatesCovarianceThroughG) {
  // No new noise, Sigma = I. theta = 0, v = 2, dt = 0.5:
  // G = I with G(1,2) = v * dt * cos(0) = 1, so
  // G I G^T = [[1, 0, 0], [0, 2, 1], [0, 1, 1]]
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, 0.0}, 1.0, 0.0, 0.0));
  ekf.predict({2.0, 0.0}, 0.5);

  Eigen::Matrix3d expected;
  expected << 1.0, 0.0, 0.0,
              0.0, 2.0, 1.0,
              0.0, 1.0, 1.0;
  EXPECT_TRUE(ekf.covariance().isApprox(expected, 1e-12))
      << "got\n" << ekf.covariance();
}

// G and V must come from the mean BEFORE it moves (the heading at the start of the step).
TEST(EkfPredict, JacobiansUseHeadingBeforeTheStep) {
  // Start facing east with a big turn in one step. With the heading before the
  // step (theta = 0), V's v column is (dt, 0, 0), so all speed noise lands in x.
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, 0.0}, 0.0, 0.3, 0.0));
  ekf.predict({1.0, kPi / 2}, 1.0);

  const Eigen::Matrix3d& p = ekf.covariance();
  EXPECT_NEAR(p(0, 0), 0.09, 1e-12);  // dt^2 * sigma_v^2
  EXPECT_NEAR(p(1, 1), 0.0, 1e-12);   // would be 0.09 if theta after the turn were used
}

TEST(EkfPredict, ZeroNoiseAndZeroCovarianceStayZero) {
  ekf_loc::Ekf ekf(make_config(kStart, 0.0, 0.0, 0.0));
  for (const auto& u : control_sequence(100)) ekf.predict(u, 0.1);
  EXPECT_TRUE(ekf.covariance().isZero(1e-15));
}

// G's last row is (0, 0, 1) and V's is (0, dt), so the heading variance grows by
// exactly dt^2 * sigma_omega^2 every step.
TEST(EkfPredict, HeadingVarianceGrowsLinearly) {
  const double sigma_omega = 0.05;
  const double dt = 0.1;
  const Eigen::Matrix3d p0 = small_initial_covariance();
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, sigma_omega));

  const int n = 600;
  for (const auto& u : control_sequence(n)) ekf.predict(u, dt);

  const double expected = p0(2, 2) + n * dt * dt * sigma_omega * sigma_omega;
  EXPECT_NEAR(ekf.covariance()(2, 2), expected, 1e-12);
}

// ---------------------------------------------------------------------------
// 4. predict: properties of the covariance over a long run
// ---------------------------------------------------------------------------

// The "volume" of the uncertainty, det(Sigma), grows every step: det(G) = 1, so
// G Sigma G^T keeps the volume, and adding the noise term V M V^T enlarges it.
// (The trace does NOT have to grow every step: correlations between heading and
// position can make one variance shrink slightly while others grow.)
TEST(EkfPredict, UncertaintyVolumeGrowsEveryStep) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  double previous = ekf.covariance().determinant();
  int k = 0;
  for (const auto& u : control_sequence(600)) {
    ekf.predict(u, 0.1);
    const double current = ekf.covariance().determinant();
    ASSERT_GT(current, previous) << "step " << k;
    previous = current;
    ++k;
  }
}

TEST(EkfPredict, UncertaintyGrowsOverTheRun) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  const double start_trace = ekf.covariance().trace();
  const auto us = control_sequence(600);
  for (int k = 0; k < 300; ++k) ekf.predict(us[k], 0.1);
  const double mid_trace = ekf.covariance().trace();
  for (int k = 300; k < 600; ++k) ekf.predict(us[k], 0.1);
  const double end_trace = ekf.covariance().trace();

  EXPECT_GT(mid_trace, start_trace);
  EXPECT_GT(end_trace, mid_trace);
}

TEST(EkfPredict, CovarianceStaysSymmetric) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  for (const auto& u : control_sequence(600)) ekf.predict(u, 0.1);
  EXPECT_LT(max_asymmetry(ekf.covariance()), 1e-12) << ekf.covariance();
}

TEST(EkfPredict, CovarianceStaysPositiveDefinite) {
  ekf_loc::Ekf ekf(make_config(kStart, kInitialSigma, 0.1, 0.05));
  for (const auto& u : control_sequence(600)) {
    ekf.predict(u, 0.1);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(ekf.covariance());
    ASSERT_GT(solver.eigenvalues().minCoeff(), 0.0);
  }
}

// Position uncertainty grows faster than heading uncertainty over time,
// because heading errors keep pushing the position sideways.
TEST(EkfPredict, PositionUncertaintyGrowsFasterThanLinear) {
  ekf_loc::Ekf ekf(make_config(kStart, 0.0, 0.0, 0.05));  // heading noise only
  const ekf_loc::Control u{1.0, 0.1};
  for (int k = 0; k < 100; ++k) ekf.predict(u, 0.1);
  const double after_100 = ekf.covariance()(0, 0) + ekf.covariance()(1, 1);
  for (int k = 0; k < 100; ++k) ekf.predict(u, 0.1);
  const double after_200 = ekf.covariance()(0, 0) + ekf.covariance()(1, 1);

  EXPECT_GT(after_200, 4.0 * after_100);  // linear growth would give exactly 2x
}
