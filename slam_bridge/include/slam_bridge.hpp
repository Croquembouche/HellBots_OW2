#pragma once
#include <cstdint>
#include <utility>
#include <vector>

// Simple C++ side class that either stubs or wraps ORB-SLAM3.
// Python sees this through pybind11 as class `SlamSystem`.

class SlamSystemCxx {
public:
  // voc_path: path to ORBvoc.txt (unused in stub)
  // settings_yaml: monocular settings file (unused in stub)
  // use_viewer: whether to enable Pangolin viewer (unused in stub)
  SlamSystemCxx(const char* voc_path, const char* settings_yaml, bool use_viewer);
  ~SlamSystemCxx();

  // Track a BGR frame (HxWx3, row-major) at timestamp ts_sec.
  // Returns: (Twc row-major 4x4 doubles, tracking_state)
  // tracking_state convention: 0 = LOST, 1 = OK
  std::pair<std::vector<double>, int>
  track_monocular(const std::uint8_t* bgr, int width, int height, double ts_sec);

  void reset();
  void shutdown();

private:
  // PIMPL or raw pointers to underlying SLAM system when enabled.
  struct Impl;
  Impl* impl_;  // nullptr in stub
};
