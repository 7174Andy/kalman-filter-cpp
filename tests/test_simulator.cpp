#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/config.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/simulator.hpp"

namespace {

constexpr int kSamples = 10000;

struct Stats {
  double mean;
  double stddev;
};

Stats stats(const std::vector<double>& values) {
  double sum = 0.0;
  for (double v : values) sum += v;
  const double mean = sum / static_cast<double>(values.size());

  double sq = 0.0;
  for (double v : values) sq += (v - mean) * (v - mean);
  const double stddev = std::sqrt(sq / static_cast<double>(values.size() - 1));
  return {mean, stddev};
}

// Draws kSamples noisy controls and returns the errors (noisy - true) for v and omega.
void sample_errors(ekf_loc::Simulator& sim, const ekf_loc::Control& u,
                   std::vector<double>& v_err, std::vector<double>& omega_err) {
  v_err.clear();
  omega_err.clear();
  for (int k = 0; k < kSamples; ++k) {
    const auto noisy = sim.noisy_control(u);
    v_err.push_back(noisy.v - u.v);
    omega_err.push_back(noisy.omega - u.omega);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. True pose: starts at the config and moves exactly, with no noise
// ---------------------------------------------------------------------------

TEST(Simulator, StartsAtConfiguredPose) {
  const ekf_loc::SimConfig config;
  const ekf_loc::Simulator sim(config);

  EXPECT_DOUBLE_EQ(sim.true_pose().x, config.start.x);
  EXPECT_DOUBLE_EQ(sim.true_pose().y, config.start.y);
  EXPECT_DOUBLE_EQ(sim.true_pose().theta, config.start.theta);
}

TEST(Simulator, StepMatchesMotionModel) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{config.v, config.omega};

  sim.step(u);
  const auto expected = ekf_loc::move(config.start, u, config.dt);

  EXPECT_DOUBLE_EQ(sim.true_pose().x, expected.x);
  EXPECT_DOUBLE_EQ(sim.true_pose().y, expected.y);
  EXPECT_DOUBLE_EQ(sim.true_pose().theta, expected.theta);
}

TEST(Simulator, ManyStepsMatchMotionModel) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{config.v, config.omega};

  ekf_loc::Pose expected = config.start;
  for (int k = 0; k < config.num_steps; ++k) {
    sim.step(u);
    expected = ekf_loc::move(expected, u, config.dt);
  }

  EXPECT_DOUBLE_EQ(sim.true_pose().x, expected.x);
  EXPECT_DOUBLE_EQ(sim.true_pose().y, expected.y);
  EXPECT_DOUBLE_EQ(sim.true_pose().theta, expected.theta);
}

// Drawing noisy controls must never move the true robot.
TEST(Simulator, NoisyControlDoesNotChangeTruePose) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{config.v, config.omega};

  for (int k = 0; k < 100; ++k) {
    sim.noisy_control(u);
  }

  EXPECT_DOUBLE_EQ(sim.true_pose().x, config.start.x);
  EXPECT_DOUBLE_EQ(sim.true_pose().y, config.start.y);
  EXPECT_DOUBLE_EQ(sim.true_pose().theta, config.start.theta);
}

// ---------------------------------------------------------------------------
// 2. Zero noise: sigma = 0 must give the exact control back
// ---------------------------------------------------------------------------

TEST(Simulator, ZeroSigmaReturnsExactControl) {
  ekf_loc::SimConfig config;
  config.sigma_v = 0.0;
  config.sigma_omega = 0.0;
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{1.0, 0.1};

  for (int k = 0; k < 100; ++k) {
    const auto noisy = sim.noisy_control(u);
    ASSERT_EQ(noisy.v, u.v) << "sample " << k;
    ASSERT_EQ(noisy.omega, u.omega) << "sample " << k;
  }
}

TEST(Simulator, ZeroSigmaOnOneChannelOnly) {
  ekf_loc::SimConfig config;
  config.sigma_v = 0.0;  // v exact, omega still noisy
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{1.0, 0.1};

  bool omega_changed = false;
  for (int k = 0; k < 100; ++k) {
    const auto noisy = sim.noisy_control(u);
    ASSERT_EQ(noisy.v, u.v) << "sample " << k;
    if (noisy.omega != u.omega) omega_changed = true;
  }
  EXPECT_TRUE(omega_changed);
}

// ---------------------------------------------------------------------------
// 3. Noise statistics: zero mean, standard deviation sigma, independent
// ---------------------------------------------------------------------------

TEST(Simulator, ConsecutiveSamplesDiffer) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  const ekf_loc::Control u{config.v, config.omega};

  const auto first = sim.noisy_control(u);
  const auto second = sim.noisy_control(u);
  EXPECT_NE(first.v, second.v);
  EXPECT_NE(first.omega, second.omega);
}

// With 10,000 samples the sample mean is accurate to about sigma / 100,
// so the tolerances below are about 4 standard errors (fails ~1 in 10,000 seeds).

TEST(Simulator, NoiseMeanNearZero) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> v_err, omega_err;
  sample_errors(sim, {config.v, config.omega}, v_err, omega_err);

  EXPECT_NEAR(stats(v_err).mean, 0.0, 4.0 * config.sigma_v / 100.0);
  EXPECT_NEAR(stats(omega_err).mean, 0.0, 4.0 * config.sigma_omega / 100.0);
}

TEST(Simulator, NoiseStdNearSigma) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> v_err, omega_err;
  sample_errors(sim, {config.v, config.omega}, v_err, omega_err);

  EXPECT_NEAR(stats(v_err).stddev, config.sigma_v, 0.03 * config.sigma_v);
  EXPECT_NEAR(stats(omega_err).stddev, config.sigma_omega, 0.03 * config.sigma_omega);
}

TEST(Simulator, AboutTwoThirdsWithinOneSigma) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> v_err, omega_err;
  sample_errors(sim, {config.v, config.omega}, v_err, omega_err);

  int inside = 0;
  for (double e : v_err) {
    if (std::abs(e) <= config.sigma_v) ++inside;
  }
  const double fraction = static_cast<double>(inside) / kSamples;
  EXPECT_NEAR(fraction, 0.6827, 0.02);  // Gaussian: 68.27% within 1 sigma
}

TEST(Simulator, VAndOmegaNoiseAreUncorrelated) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> v_err, omega_err;
  sample_errors(sim, {config.v, config.omega}, v_err, omega_err);

  const Stats sv = stats(v_err);
  const Stats so = stats(omega_err);
  double cov = 0.0;
  for (int k = 0; k < kSamples; ++k) {
    cov += (v_err[k] - sv.mean) * (omega_err[k] - so.mean);
  }
  cov /= (kSamples - 1);
  const double correlation = cov / (sv.stddev * so.stddev);
  EXPECT_NEAR(correlation, 0.0, 0.05);
}

// With the "sigma * standard normal" design, doubling sigma exactly doubles
// every error for the same seed. (Remove this test if you change the design.)
TEST(Simulator, NoiseScalesLinearlyWithSigma) {
  ekf_loc::SimConfig small;
  ekf_loc::SimConfig large;
  small.sigma_v = 0.1;
  large.sigma_v = 0.2;
  ekf_loc::Simulator a(small);
  ekf_loc::Simulator b(large);
  const ekf_loc::Control u{1.0, 0.1};

  for (int k = 0; k < 100; ++k) {
    const double err_small = a.noisy_control(u).v - u.v;
    const double err_large = b.noisy_control(u).v - u.v;
    ASSERT_NEAR(err_large, 2.0 * err_small, 1e-12) << "sample " << k;
  }
}
