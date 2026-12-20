# kalman-filter-cpp

A C++ library (`ekf_loc`) for landmark-based EKF localization, with a small demo app and unit tests. Work in progress: angle wrapping and landmark map loading are in place so far.

## Requirements

- CMake 3.16 or newer
- A compiler with C++20 support, including `<numbers>` (e.g. GCC 10+)
- GoogleTest

On Ubuntu/Debian (including WSL):

```bash
sudo apt install build-essential cmake libgtest-dev
```

## Build

From the repository root:

```bash
cmake -S . -B build
cmake --build build -j4
```

Warnings are treated as errors (`-Wall -Wextra -Werror`).

## Run the tests

Build first, then:

```bash
ctest --test-dir build --output-on-failure
```

`--test-dir` needs CMake 3.20 or newer. On older versions, use `cd build && ctest --output-on-failure`.

To run only some tests, filter by name:

```bash
ctest --test-dir build -R LoadLandmarks --output-on-failure
```

Or run the GoogleTest binary directly:

```bash
./build/tests/unit_tests --gtest_filter='WrapAngle.*'
```

To add a test file, put it in `tests/` and add it to `unit_tests` in `tests/CMakeLists.txt`.

## Run the app

The app reads `data/input.csv` relative to the current directory, so run it from the repository root:

```bash
./build/app
```

`data/` is ignored by git, so in a fresh clone you need to create the file yourself:

```csv
id,x,y
0,1.0,2.0
1,-3.5,4.25
```

The app prints the number of landmarks loaded, then the x coordinate of each one.
