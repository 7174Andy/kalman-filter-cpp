#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>

#include "ekf_loc/config.hpp"
#include "ekf_loc/motion_model.hpp"
#include "ekf_loc/sensor_model.hpp"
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

// The default landmark map (data/landmarks.csv).
std::vector<ekf_loc::Landmark> default_map() {
  return {{0, 5.0, 0.5},   {1, 13.0, 3.0},  {2, 2.5, 6.0},    {3, -1.0, 12.5},
          {4, -9.0, 9.0},  {5, -5.5, -1.0}, {6, -12.0, -4.5}, {7, -2.0, -6.0},
          {8, 4.0, -12.5}, {9, 9.5, -8.5}};
}

std::vector<int> ids(const std::vector<ekf_loc::Measurement>& zs) {
  std::vector<int> out;
  for (const auto& z : zs) out.push_back(z.landmark_id);
  return out;
}

ekf_loc::SimConfig no_sensor_noise() {
  ekf_loc::SimConfig config;
  config.sigma_range = 0.0;
  config.sigma_bearing = 0.0;
  return config;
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

// ---------------------------------------------------------------------------
// 4. observe: which landmarks are measured
// ---------------------------------------------------------------------------

// At the start pose (10, 0, pi/2) only landmarks 0 and 1 are within 8 m.
TEST(SimulatorObserve, SeesVisibleLandmarksAtStart) {
  ekf_loc::Simulator sim(ekf_loc::SimConfig{});
  EXPECT_EQ(ids(sim.observe(default_map())), (std::vector<int>{0, 1}));
}

TEST(SimulatorObserve, OneMeasurementPerVisibleLandmark) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  const auto map = default_map();
  const ekf_loc::Control u{config.v, config.omega};

  for (int k = 0; k < config.num_steps; ++k) {
    sim.step(u);
    const auto zs = sim.observe(map);
    const auto expected = ekf_loc::visible(sim.true_pose(), map, config.max_range);
    ASSERT_EQ(zs.size(), expected.size()) << "step " << k;
    for (std::size_t i = 0; i < zs.size(); ++i) {
      ASSERT_EQ(zs[i].landmark_id, expected[i].id) << "step " << k;
    }
  }
}

TEST(SimulatorObserve, EmptyMapGivesNoMeasurements) {
  ekf_loc::Simulator sim(ekf_loc::SimConfig{});
  EXPECT_TRUE(sim.observe({}).empty());
}

TEST(SimulatorObserve, NothingInRangeGivesNoMeasurements) {
  ekf_loc::Simulator sim(ekf_loc::SimConfig{});
  EXPECT_TRUE(sim.observe({{0, 100.0, 100.0}}).empty());
}

TEST(SimulatorObserve, UsesConfiguredMaxRange) {
  ekf_loc::SimConfig config;
  config.max_range = 30.0;  // sees the whole map
  ekf_loc::Simulator sim(config);
  EXPECT_EQ(sim.observe(default_map()).size(), 10u);
}

TEST(SimulatorObserve, KeepsMapOrder) {
  ekf_loc::Simulator sim(ekf_loc::SimConfig{});  // robot at (10, 0)
  const std::vector<ekf_loc::Landmark> map = {{8, 12.0, 0.0}, {3, 10.0, 2.0}, {5, 9.0, 0.0}};
  EXPECT_EQ(ids(sim.observe(map)), (std::vector<int>{8, 3, 5}));
}

// ---------------------------------------------------------------------------
// 5. observe: measured values
// ---------------------------------------------------------------------------

TEST(SimulatorObserve, ZeroSensorNoiseMatchesMeasure) {
  const ekf_loc::SimConfig config = no_sensor_noise();
  ekf_loc::Simulator sim(config);
  const auto map = default_map();
  const ekf_loc::Control u{config.v, config.omega};

  for (int k = 0; k < config.num_steps; ++k) {
    sim.step(u);
    for (const auto& z : sim.observe(map)) {
      const auto exact = ekf_loc::measure(sim.true_pose(), map.at(z.landmark_id));
      ASSERT_EQ(z.range, exact.range) << "step " << k << ", landmark " << z.landmark_id;
      ASSERT_EQ(z.bearing, exact.bearing) << "step " << k << ", landmark " << z.landmark_id;
    }
  }
}

TEST(SimulatorObserve, NoiseChangesMeasurements) {
  ekf_loc::Simulator sim(ekf_loc::SimConfig{});
  const ekf_loc::Landmark l{0, 13.0, 0.0};  // 3 m east of the start
  const auto z = sim.observe({l});
  const auto exact = ekf_loc::measure(sim.true_pose(), l);

  ASSERT_EQ(z.size(), 1u);
  EXPECT_NE(z[0].range, exact.range);
  EXPECT_NE(z[0].bearing, exact.bearing);
}

// Sensor noise must come from sigma_range / sigma_bearing, not the odometry sigmas.
TEST(SimulatorObserve, UsesSensorNoiseNotOdometryNoise) {
  const ekf_loc::Landmark l{0, 13.0, 0.0};

  ekf_loc::SimConfig quiet_sensor;  // noisy wheels, perfect sensor
  quiet_sensor.sigma_v = 0.5;
  quiet_sensor.sigma_omega = 0.5;
  quiet_sensor.sigma_range = 0.0;
  quiet_sensor.sigma_bearing = 0.0;
  ekf_loc::Simulator a(quiet_sensor);
  const auto exact = ekf_loc::measure(a.true_pose(), l);
  for (int k = 0; k < 100; ++k) {
    const auto z = a.observe({l});
    ASSERT_EQ(z.at(0).range, exact.range) << "sample " << k;
    ASSERT_EQ(z.at(0).bearing, exact.bearing) << "sample " << k;
  }

  ekf_loc::SimConfig quiet_wheels;  // perfect wheels, noisy sensor
  quiet_wheels.sigma_v = 0.0;
  quiet_wheels.sigma_omega = 0.0;
  ekf_loc::Simulator b(quiet_wheels);
  EXPECT_NE(b.observe({l}).at(0).range, exact.range);
}

TEST(SimulatorObserve, BearingStaysWrappedWithNoise) {
  // Landmark almost directly behind (bearing near pi) with large bearing noise.
  ekf_loc::SimConfig config;
  config.sigma_bearing = 0.5;
  ekf_loc::Simulator sim(config);  // robot at (10, 0) facing north
  const ekf_loc::Landmark behind{0, 10.01, -3.0};

  for (int k = 0; k < 2000; ++k) {
    const auto z = sim.observe({behind});
    ASSERT_GE(z.at(0).bearing, -std::numbers::pi) << "sample " << k;
    ASSERT_LT(z.at(0).bearing, std::numbers::pi) << "sample " << k;
  }
}

TEST(SimulatorObserve, ObserveDoesNotChangeTruePose) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  for (int k = 0; k < 100; ++k) sim.observe(default_map());

  EXPECT_DOUBLE_EQ(sim.true_pose().x, config.start.x);
  EXPECT_DOUBLE_EQ(sim.true_pose().y, config.start.y);
  EXPECT_DOUBLE_EQ(sim.true_pose().theta, config.start.theta);
}

// ---------------------------------------------------------------------------
// 6. observe: noise statistics (10,000 samples, landmark straight ahead)
// ---------------------------------------------------------------------------

namespace {

// Landmark 3 m straight ahead of the start pose, so the true bearing is 0
// and bearing noise never comes near the +/-pi wrap.
void sample_measurement_errors(ekf_loc::Simulator& sim, std::vector<double>& range_err,
                               std::vector<double>& bearing_err) {
  const ekf_loc::Landmark ahead{0, 10.0, 3.0};
  const auto exact = ekf_loc::measure(sim.true_pose(), ahead);
  range_err.clear();
  bearing_err.clear();
  for (int k = 0; k < kSamples; ++k) {
    const auto z = sim.observe({ahead}).at(0);
    range_err.push_back(z.range - exact.range);
    bearing_err.push_back(z.bearing - exact.bearing);
  }
}

}  // namespace

TEST(SimulatorObserve, MeasurementNoiseMeanNearZero) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> range_err, bearing_err;
  sample_measurement_errors(sim, range_err, bearing_err);

  EXPECT_NEAR(stats(range_err).mean, 0.0, 4.0 * config.sigma_range / 100.0);
  EXPECT_NEAR(stats(bearing_err).mean, 0.0, 4.0 * config.sigma_bearing / 100.0);
}

TEST(SimulatorObserve, MeasurementNoiseStdNearSigma) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> range_err, bearing_err;
  sample_measurement_errors(sim, range_err, bearing_err);

  EXPECT_NEAR(stats(range_err).stddev, config.sigma_range, 0.03 * config.sigma_range);
  EXPECT_NEAR(stats(bearing_err).stddev, config.sigma_bearing, 0.03 * config.sigma_bearing);
}

TEST(SimulatorObserve, RangeAndBearingNoiseAreUncorrelated) {
  const ekf_loc::SimConfig config;
  ekf_loc::Simulator sim(config);
  std::vector<double> range_err, bearing_err;
  sample_measurement_errors(sim, range_err, bearing_err);

  const Stats sr = stats(range_err);
  const Stats sb = stats(bearing_err);
  double cov = 0.0;
  for (int k = 0; k < kSamples; ++k) {
    cov += (range_err[k] - sr.mean) * (bearing_err[k] - sb.mean);
  }
  cov /= (kSamples - 1);
  EXPECT_NEAR(cov / (sr.stddev * sb.stddev), 0.0, 0.05);
}
