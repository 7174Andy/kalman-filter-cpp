#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/config.hpp"
#include "ekf_loc/ekf.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/sensor_model.hpp"
#include "ekf_loc/angle.hpp"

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

// --- helpers for the update tests ---

// Same as make_config, plus the sensor noise used by update().
ekf_loc::SimConfig make_config(const ekf_loc::Pose& start, double initial_sigma,
                               double sigma_v, double sigma_omega, double sigma_range,
                               double sigma_bearing) {
  ekf_loc::SimConfig config = make_config(start, initial_sigma, sigma_v, sigma_omega);
  config.sigma_range = sigma_range;
  config.sigma_bearing = sigma_bearing;
  return config;
}

// The measurement a perfect sensor would give from pose p.
ekf_loc::Measurement perfect(const ekf_loc::Pose& p, const ekf_loc::Landmark& l) {
  return ekf_loc::measure(p, l);
}

double position_error(const ekf_loc::Pose& a, const ekf_loc::Pose& b) {
  return std::hypot(a.x - b.x, a.y - b.y);
}

bool positive_definite(const Eigen::Matrix3d& m) {
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(m);
  return solver.eigenvalues().minCoeff() > 0.0;
}

const ekf_loc::Landmark kLandmark0{0, 5.0, 0.5};
const ekf_loc::Landmark kLandmark1{1, 13.0, 3.0};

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

// ---------------------------------------------------------------------------
// 5. update: the mean
// ---------------------------------------------------------------------------

// If the measurement is exactly what the filter expects, the innovation is zero
// and the mean must not move.
TEST(EkfUpdate, ExpectedMeasurementDoesNotMoveMean) {
  ekf_loc::Ekf ekf(make_config(kStart, 0.2, 0.1, 0.05, 0.1, 0.05));
  const ekf_loc::Pose before = ekf.pose();
  ekf.update(perfect(before, kLandmark0), kLandmark0);

  EXPECT_NEAR(ekf.pose().x, before.x, 1e-12);
  EXPECT_NEAR(ekf.pose().y, before.y, 1e-12);
  EXPECT_NEAR(ekf.pose().theta, before.theta, 1e-12);
}

// The worked example: the estimate is 20 cm too far east; a range measurement
// from the true pose says the landmark is closer than expected.
TEST(EkfUpdate, RangeMeasurementPullsEstimateTowardTruth) {
  const ekf_loc::Pose truth{10.0, 0.0, kPi / 2};
  const ekf_loc::Pose estimate{10.2, 0.0, kPi / 2};
  ekf_loc::Ekf ekf(make_config(estimate, 0.3, 0.1, 0.05, 0.05, 0.05));

  const double before = position_error(ekf.pose(), truth);
  ekf.update(perfect(truth, kLandmark0), kLandmark0);
  const double after = position_error(ekf.pose(), truth);

  EXPECT_LT(after, before);
  EXPECT_LT(ekf.pose().x, estimate.x);  // moved back west, toward the truth
}

TEST(EkfUpdate, TwoLandmarksCorrectMoreThanOne) {
  const ekf_loc::Pose truth{10.0, 0.0, kPi / 2};
  const ekf_loc::Pose estimate{10.3, -0.2, kPi / 2 + 0.05};
  const auto config = make_config(estimate, 0.3, 0.1, 0.05, 0.05, 0.02);

  ekf_loc::Ekf one(config);
  one.update(perfect(truth, kLandmark0), kLandmark0);

  ekf_loc::Ekf two(config);
  two.update(perfect(truth, kLandmark0), kLandmark0);
  two.update(perfect(truth, kLandmark1), kLandmark1);

  EXPECT_LT(position_error(two.pose(), truth), position_error(one.pose(), truth));
}

// A very noisy sensor should barely move the estimate.
TEST(EkfUpdate, NoisySensorBarelyMovesEstimate) {
  const ekf_loc::Pose truth{10.0, 0.0, kPi / 2};
  const ekf_loc::Pose estimate{10.2, 0.0, kPi / 2};
  ekf_loc::Ekf ekf(make_config(estimate, 0.1, 0.1, 0.05, 1000.0, 1000.0));
  ekf.update(perfect(truth, kLandmark0), kLandmark0);

  EXPECT_NEAR(ekf.pose().x, estimate.x, 1e-6);
  EXPECT_NEAR(ekf.pose().y, estimate.y, 1e-6);
}

// A very precise sensor and an unsure estimate: after the update, the estimate
// should predict (almost) exactly the measured range.
TEST(EkfUpdate, PreciseSensorIsTrustedAlmostFully) {
  const ekf_loc::Pose truth{10.0, 0.0, kPi / 2};
  const ekf_loc::Pose estimate{10.2, 0.0, kPi / 2};
  ekf_loc::Ekf ekf(make_config(estimate, 1.0, 0.1, 0.05, 1e-4, 10.0));
  const auto z = perfect(truth, kLandmark0);
  ekf.update(z, kLandmark0);

  EXPECT_NEAR(ekf_loc::measure(ekf.pose(), kLandmark0).range, z.range, 1e-3);
}

// Predicted bearing is just below +pi, measured just above -pi: they are 0.02 rad
// apart, not 6.26. Without wrapping the innovation, the heading would jump.
TEST(EkfUpdate, BearingInnovationIsWrapped) {
  const ekf_loc::Landmark behind{0, -4.0, 0.0};
  const ekf_loc::Pose truth{0.0, 0.0, -0.01};    // landmark appears at -pi + 0.01
  const ekf_loc::Pose estimate{0.0, 0.0, 0.01};  // expects it at  pi - 0.01
  ekf_loc::Ekf ekf(make_config(estimate, 0.05, 0.1, 0.05, 0.1, 0.01));
  ekf.update(perfect(truth, behind), behind);

  const double change = ekf_loc::wrap_angle(ekf.pose().theta - estimate.theta);
  EXPECT_LT(std::abs(change), 0.05);   // a small correction, not a ~2*pi jump
  EXPECT_LT(change, 0.0);              // toward the truth (heading decreases)
}

// The truth is just past +pi (i.e. at -pi + 0.01); the estimate is just below +pi.
// The correction pushes the heading up across +pi, so it must be wrapped.
TEST(EkfUpdate, HeadingStaysWrapped) {
  const ekf_loc::Landmark ahead{0, -5.0, 0.3};
  const ekf_loc::Pose truth{0.0, 0.0, -kPi + 0.01};
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, kPi - 0.01}, 0.2, 0.1, 0.05, 0.1, 0.01));
  for (int k = 0; k < 20; ++k) {
    ekf.update(perfect(truth, ahead), ahead);
    ASSERT_GE(ekf.pose().theta, -kPi) << "update " << k;
    ASSERT_LT(ekf.pose().theta, kPi) << "update " << k;
  }
  // And it should end up near the truth's heading.
  EXPECT_LT(std::abs(ekf_loc::wrap_angle(ekf.pose().theta - truth.theta)), 0.005);
}

// ---------------------------------------------------------------------------
// 6. update: the covariance
// ---------------------------------------------------------------------------

// The update formula written out independently in the test.
TEST(EkfUpdate, MatchesUpdateEquations) {
  const ekf_loc::Pose truth{10.0, 0.0, kPi / 2};
  const ekf_loc::Pose estimate{10.2, -0.1, kPi / 2 + 0.03};
  const auto config = make_config(estimate, 0.3, 0.1, 0.05, 0.1, 0.05);
  ekf_loc::Ekf ekf(config);

  // Reference computation.
  const Eigen::Matrix3d sigma = ekf.covariance();
  const Eigen::Matrix<double, 2, 3> h = ekf_loc::jacobian(estimate, kLandmark0);
  const auto z = perfect(truth, kLandmark0);
  const auto z_hat = ekf_loc::measure(estimate, kLandmark0);
  const Eigen::Vector2d y(z.range - z_hat.range, ekf_loc::wrap_angle(z.bearing - z_hat.bearing));
  const Eigen::Matrix2d q =
      Eigen::Vector2d(config.sigma_range * config.sigma_range,
                      config.sigma_bearing * config.sigma_bearing).asDiagonal();
  const Eigen::Matrix2d s = h * sigma * h.transpose() + q;
  const Eigen::Matrix<double, 3, 2> k = sigma * h.transpose() * s.inverse();
  const Eigen::Vector3d mu =
      Eigen::Vector3d(estimate.x, estimate.y, estimate.theta) + k * y;
  const Eigen::Matrix3d sigma_after = (Eigen::Matrix3d::Identity() - k * h) * sigma;

  ekf.update(z, kLandmark0);

  EXPECT_NEAR(ekf.pose().x, mu(0), 1e-12);
  EXPECT_NEAR(ekf.pose().y, mu(1), 1e-12);
  EXPECT_NEAR(ekf.pose().theta, ekf_loc::wrap_angle(mu(2)), 1e-12);
  EXPECT_LT((ekf.covariance() - sigma_after).cwiseAbs().maxCoeff(), 1e-12)
      << "got\n" << ekf.covariance() << "\nexpected\n" << sigma_after;
}

// Uses the sensor noise (sigma_range, sigma_bearing), squared, as Q.
TEST(EkfUpdate, UsesSquaredSensorNoise) {
  // Estimate at origin facing east, landmark at (5, 0): H = [[-1, 0, 0], [0, -0.2, -1]].
  // With Sigma = I and only the range row mattering (huge bearing noise),
  // the x variance after the update is 1 - 1 / (1 + sigma_r^2).
  const double sigma_r = 0.5;
  ekf_loc::Ekf ekf(make_config({0.0, 0.0, 0.0}, 1.0, 0.1, 0.05, sigma_r, 1e6));
  const ekf_loc::Landmark l{0, 5.0, 0.0};
  ekf.update(perfect({0.0, 0.0, 0.0}, l), l);

  const double expected = 1.0 - 1.0 / (1.0 + sigma_r * sigma_r);  // 0.2
  EXPECT_NEAR(ekf.covariance()(0, 0), expected, 1e-9);
}

TEST(EkfUpdate, UncertaintyShrinks) {
  ekf_loc::Ekf ekf(make_config(kStart, 0.3, 0.1, 0.05, 0.1, 0.05));
  const Eigen::Matrix3d before = ekf.covariance();
  ekf.update(perfect(kStart, kLandmark0), kLandmark0);
  const Eigen::Matrix3d after = ekf.covariance();

  EXPECT_LT(after.determinant(), before.determinant());
  for (int i = 0; i < 3; ++i) {
    EXPECT_LE(after(i, i), before(i, i) + 1e-15) << "diagonal " << i;
  }
}

// The covariance shrinks by the same amount whatever the measurement value:
// it depends only on where the filter thinks it is, not on what was measured.
TEST(EkfUpdate, CovarianceDoesNotDependOnMeasuredValue) {
  const auto config = make_config(kStart, 0.3, 0.1, 0.05, 0.1, 0.05);
  ekf_loc::Ekf a(config);
  ekf_loc::Ekf b(config);
  auto z = perfect(kStart, kLandmark0);
  a.update(z, kLandmark0);
  z.range += 0.3;
  z.bearing += 0.02;
  b.update(z, kLandmark0);

  EXPECT_TRUE(a.covariance().isApprox(b.covariance(), 1e-12));
}

// ---------------------------------------------------------------------------
// 7. predict + update over a whole run
// ---------------------------------------------------------------------------

// The EKF gets biased odometry; dead reckoning drifts, the EKF stays close
// to the truth thanks to (perfect) landmark measurements.
TEST(EkfUpdate, UpdatesKeepEstimateNearTruth) {
  const std::vector<ekf_loc::Landmark> map = {
      {0, 5.0, 0.5},   {1, 13.0, 3.0},  {2, 2.5, 6.0},    {3, -1.0, 12.5},
      {4, -9.0, 9.0},  {5, -5.5, -1.0}, {6, -12.0, -4.5}, {7, -2.0, -6.0},
      {8, 4.0, -12.5}, {9, 9.5, -8.5}};
  const ekf_loc::Control u{1.0, 0.1};
  const ekf_loc::Control biased{1.05, 0.11};  // odometry slightly wrong every step
  const double dt = 0.1;

  ekf_loc::Ekf ekf(make_config(kStart, 0.01, 0.1, 0.05, 0.1, 0.05));
  ekf_loc::Pose truth = kStart;
  ekf_loc::Pose dr = kStart;
  double worst = 0.0;
  for (int k = 0; k < 600; ++k) {
    truth = ekf_loc::move(truth, u, dt);
    dr = ekf_loc::move(dr, biased, dt);
    ekf.predict(biased, dt);
    for (const auto& l : ekf_loc::visible(truth, map, 8.0)) {
      ekf.update(perfect(truth, l), l);
    }
    worst = std::max(worst, position_error(ekf.pose(), truth));
  }

  EXPECT_GT(position_error(dr, truth), 3.0);  // dead reckoning is far off
  EXPECT_LT(worst, 0.5);                      // the EKF never strays far
}

TEST(EkfUpdate, CovarianceStaysSymmetricAndPositiveDefinite) {
  const std::vector<ekf_loc::Landmark> map = {{0, 5.0, 0.5}, {1, 13.0, 3.0}, {2, 2.5, 6.0}};
  ekf_loc::Ekf ekf(make_config(kStart, 0.01, 0.1, 0.05, 0.1, 0.05));
  ekf_loc::Pose truth = kStart;
  const ekf_loc::Control u{1.0, 0.1};
  for (int k = 0; k < 600; ++k) {
    truth = ekf_loc::move(truth, u, 0.1);
    ekf.predict(u, 0.1);
    for (const auto& l : ekf_loc::visible(truth, map, 8.0)) {
      ekf.update(perfect(truth, l), l);
    }
    ASSERT_LT(max_asymmetry(ekf.covariance()), 1e-12) << "step " << k;
    ASSERT_TRUE(positive_definite(ekf.covariance())) << "step " << k;
  }
}

// With landmarks in view, the uncertainty stops growing without bound.
TEST(EkfUpdate, UncertaintyStaysBoundedWithLandmarks) {
  const std::vector<ekf_loc::Landmark> map = {
      {0, 5.0, 0.5},   {1, 13.0, 3.0},  {2, 2.5, 6.0},    {3, -1.0, 12.5},
      {4, -9.0, 9.0},  {5, -5.5, -1.0}, {6, -12.0, -4.5}, {7, -2.0, -6.0},
      {8, 4.0, -12.5}, {9, 9.5, -8.5}};
  const auto config = make_config(kStart, 0.01, 0.1, 0.05, 0.1, 0.05);
  ekf_loc::Ekf with_updates(config);
  ekf_loc::Ekf predict_only(config);
  ekf_loc::Pose truth = kStart;
  const ekf_loc::Control u{1.0, 0.1};
  for (int k = 0; k < 600; ++k) {
    truth = ekf_loc::move(truth, u, 0.1);
    with_updates.predict(u, 0.1);
    predict_only.predict(u, 0.1);
    for (const auto& l : ekf_loc::visible(truth, map, 8.0)) {
      with_updates.update(perfect(truth, l), l);
    }
  }
  const double sd_with = std::sqrt(with_updates.covariance()(0, 0) + with_updates.covariance()(1, 1));
  const double sd_without = std::sqrt(predict_only.covariance()(0, 0) + predict_only.covariance()(1, 1));
  EXPECT_LT(sd_with, 0.2);               // stays at the decimetre level
  EXPECT_LT(sd_with, 0.1 * sd_without);  // far below predict-only
}
