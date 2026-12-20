#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <format>

#include "ekf_loc/map_loader.hpp"

namespace {

namespace fs = std::filesystem;

// Writes `contents` to a file in the system temp folder, named after the
// current test, and deletes it when the object goes out of scope (RAII).
class TempCsv {
 public:
  explicit TempCsv(const std::string& contents) {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    path_ = fs::temp_directory_path() /
            (std::string("ekf_loc_") + info->test_suite_name() + "_" +
             info->name() + ".csv");
    std::ofstream out(path_, std::ios::binary);  // binary: keep \r\n exactly
    out << contents;
  }

  ~TempCsv() {
    std::error_code ec;
    fs::remove(path_, ec);  // ignore errors during cleanup
  }

  TempCsv(const TempCsv&) = delete;
  TempCsv& operator=(const TempCsv&) = delete;

  std::string path() const { return path_.string(); }

 private:
  fs::path path_;
};
}  // namespace

// ---------------------------------------------------------------------------
// 1. Normal input: should load
// ---------------------------------------------------------------------------

TEST(LoadLandmarks, LoadsGoodFile) {
  TempCsv csv("id,x,y\n0,1.0,2.0\n1,-3.5,4.25\n2,0.0,0.0\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 3u);
  EXPECT_EQ(landmarks[0].id, 0);
  EXPECT_DOUBLE_EQ(landmarks[0].x, 1.0);
  EXPECT_DOUBLE_EQ(landmarks[0].y, 2.0);
  EXPECT_EQ(landmarks[1].id, 1);
  EXPECT_DOUBLE_EQ(landmarks[1].x, -3.5);
  EXPECT_DOUBLE_EQ(landmarks[1].y, 4.25);
  EXPECT_EQ(landmarks[2].id, 2);
}

TEST(LoadLandmarks, KeepsFileOrder) {
  TempCsv csv("id,x,y\n5,0,0\n2,0,0\n9,0,0\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 3u);
  EXPECT_EQ(landmarks[0].id, 5);
  EXPECT_EQ(landmarks[1].id, 2);
  EXPECT_EQ(landmarks[2].id, 9);
}

TEST(LoadLandmarks, NegativeAndDecimalValues) {
  TempCsv csv("id,x,y\n0,-12.0,-4.5\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 1u);
  EXPECT_DOUBLE_EQ(landmarks[0].x, -12.0);
  EXPECT_DOUBLE_EQ(landmarks[0].y, -4.5);
}

TEST(LoadLandmarks, IntegerCoordinates) {
  TempCsv csv("id,x,y\n0,3,4\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 1u);
  EXPECT_DOUBLE_EQ(landmarks[0].x, 3.0);
  EXPECT_DOUBLE_EQ(landmarks[0].y, 4.0);
}

TEST(LoadLandmarks, ScientificNotation) {
  TempCsv csv("id,x,y\n0,1e2,2.5e-1\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 1u);
  EXPECT_DOUBLE_EQ(landmarks[0].x, 100.0);
  EXPECT_DOUBLE_EQ(landmarks[0].y, 0.25);
}

TEST(LoadLandmarks, HeaderOnlyGivesEmpty) {
  TempCsv csv("id,x,y\n");
  EXPECT_TRUE(ekf_loc::load_landmarks(csv.path()).empty());
}

TEST(LoadLandmarks, SkipsBlankLines) {
  TempCsv csv("id,x,y\n0,1.0,2.0\n\n1,3.0,4.0\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 2u);
  EXPECT_EQ(landmarks[1].id, 1);
}

TEST(LoadLandmarks, TrailingNewlinesAreFine) {
  TempCsv csv("id,x,y\n0,1.0,2.0\n\n\n");
  EXPECT_EQ(ekf_loc::load_landmarks(csv.path()).size(), 1u);
}

TEST(LoadLandmarks, CrlfLineEndings) {
  TempCsv csv("id,x,y\r\n0,1.0,2.0\r\n1,3.0,4.0\r\n");
  const auto landmarks = ekf_loc::load_landmarks(csv.path());

  ASSERT_EQ(landmarks.size(), 2u);
  EXPECT_DOUBLE_EQ(landmarks[0].y, 2.0);
  EXPECT_DOUBLE_EQ(landmarks[1].y, 4.0);
}

TEST(LoadLandmarks, CrlfBlankLineIsSkipped) {
  // With Windows line endings a blank line is "\r", not "".
  TempCsv csv("id,x,y\r\n0,1.0,2.0\r\n\r\n1,3.0,4.0\r\n");
  EXPECT_EQ(ekf_loc::load_landmarks(csv.path()).size(), 2u);
}

// ---------------------------------------------------------------------------
// 2. Errors: should throw std::runtime_error
// ---------------------------------------------------------------------------

TEST(LoadLandmarks, MissingFileThrows) {
  EXPECT_THROW(ekf_loc::load_landmarks("/no/such/folder/landmarks.csv"),
               std::runtime_error);
}

TEST(LoadLandmarks, TooFewFieldsThrows) {
  TempCsv csv("id,x,y\n1,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, TooManyFieldsThrows) {
  TempCsv csv("id,x,y\n1,2.0,3.0,4.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, NonNumericCoordinateThrows) {
  TempCsv csv("id,x,y\n0,abc,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, NonNumericIdThrows) {
  TempCsv csv("id,x,y\nx,1.0,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, EmptyFieldThrows) {
  TempCsv csv("id,x,y\n0,,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

// ---------------------------------------------------------------------------
// 3. Strict parsing: junk the current stoi/stod calls quietly accept
// ---------------------------------------------------------------------------

TEST(LoadLandmarks, TrailingGarbageThrows) {
  TempCsv csv("id,x,y\n0,1.0abc,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, FractionalIdThrows) {
  TempCsv csv("id,x,y\n1.5,1.0,2.0\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}

TEST(LoadLandmarks, TrailingCommaThrows) {
  TempCsv csv("id,x,y\n0,1.0,2.0,\n");
  EXPECT_THROW(ekf_loc::load_landmarks(csv.path()), std::runtime_error);
}
