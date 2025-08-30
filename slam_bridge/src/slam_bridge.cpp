// --- Windows + modern GL loader must come first (for Pangolin/OpenGL) ---
#ifdef _WIN32
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #include <Windows.h>
#endif
#include <GL/glew.h>

// --- C++ / STL ---
#include <stdexcept>
#include <vector>
#include <utility>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <cmath>

// --- Our public header ---
#include "slam_bridge.hpp"

// --- pybind11 ---
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
namespace py = pybind11;

#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
// ORB-SLAM3 + deps
#include <System.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <sophus/se3.hpp>     // for SE3{f,d} builds
#include <Eigen/Core>
#endif

// ============================ Impl ============================
struct SlamSystemCxx::Impl {
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  std::unique_ptr<ORB_SLAM3::System> sys;
  bool use_viewer = false;
#endif
};

SlamSystemCxx::SlamSystemCxx(const char* voc_path,
                             const char* settings_yaml,
                             bool use_viewer)
: impl_(new Impl{})
{
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  impl_->use_viewer = use_viewer;
  impl_->sys = std::make_unique<ORB_SLAM3::System>(
      voc_path, settings_yaml, ORB_SLAM3::System::MONOCULAR, use_viewer);
#else
  (void)voc_path; (void)settings_yaml; (void)use_viewer;
#endif
}

SlamSystemCxx::~SlamSystemCxx() {
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  if (impl_ && impl_->sys) {
    try { impl_->sys->Shutdown(); } catch(...) {}
  }
#endif
  delete impl_;
}

static inline void set_identity_rowmajor(std::vector<double>& M) {
  M.assign(16, 0.0);
  M[0] = M[5] = M[10] = M[15] = 1.0;
}

// ---- helpers to detect "empty" pose depending on return type ----
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
static inline bool pose_empty(const cv::Mat& Tcw) { return Tcw.empty(); }
static inline bool pose_empty(const Sophus::SE3f&) { return false; }
static inline bool pose_empty(const Sophus::SE3d&) { return false; }

// ---- converters to Twc row-major (4x4 doubles) ----
static inline void to_Twc_rowmajor(std::vector<double>& out, const cv::Mat& Tcw) {
  if (Tcw.empty()) { set_identity_rowmajor(out); return; }
  cv::Mat Tcw64;
  if (Tcw.type() == CV_32F) Tcw.convertTo(Tcw64, CV_64F);
  else if (Tcw.type() == CV_64F) Tcw64 = Tcw;
  else Tcw.convertTo(Tcw64, CV_64F);
  cv::Mat Twc64 = Tcw64.inv();
  out.assign(16, 0.0);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      out[r*4 + c] = Twc64.at<double>(r, c);
}
static inline void to_Twc_rowmajor(std::vector<double>& out, const Sophus::SE3f& Tcw) {
  const auto Twc = Tcw.inverse().matrix().cast<double>();
  out.assign(16, 0.0);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      out[r*4 + c] = Twc(r, c);
}
static inline void to_Twc_rowmajor(std::vector<double>& out, const Sophus::SE3d& Tcw) {
  const auto Twc = Tcw.inverse().matrix();
  out.assign(16, 0.0);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      out[r*4 + c] = Twc(r, c);
}
#endif

std::pair<std::vector<double>, int>
SlamSystemCxx::track_monocular(const std::uint8_t* bgr, int width, int height, double ts_sec) {
  if (!bgr || width <= 0 || height <= 0)
    throw std::invalid_argument("track_monocular: invalid input buffer/size");

#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  cv::Mat im(height, width, CV_8UC3, const_cast<std::uint8_t*>(bgr));
  auto Tcw_any = impl_->sys->TrackMonocular(im, ts_sec);

  int state = 1;
  try { state = impl_->sys->GetTrackingState(); }
  catch(...) { /* some forks don’t expose it; leave as 1 and infer below */ }

  std::vector<double> Twc;
  if (pose_empty(Tcw_any)) {
    set_identity_rowmajor(Twc);
    state = 0;
    return {Twc, state};
  }

  to_Twc_rowmajor(Twc, Tcw_any);
  return {Twc, state};
#else
  std::vector<double> Twc;
  set_identity_rowmajor(Twc);
  return {Twc, 1};
#endif
}

void SlamSystemCxx::reset() {
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  if (impl_->sys) impl_->sys->Reset();
#endif
}

void SlamSystemCxx::shutdown() {
#if defined(SLAM_BRIDGE_WITH_ORBSLAM3)
  if (impl_->sys) impl_->sys->Shutdown();
#endif
}

// ============================ pybind11 ============================
PYBIND11_MODULE(slam_bridge, m) {
  py::class_<SlamSystemCxx>(m, "SlamSystem")
    .def(py::init<const char*, const char*, bool>(),
         py::arg("voc_path"), py::arg("settings_yaml"), py::arg("use_viewer") = false)
    .def("track_monocular",
      [](SlamSystemCxx& self,
         py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> bgr,
         double ts_sec) {
        auto info = bgr.request();
        if (info.ndim != 3 || info.shape[2] != 3)
          throw std::runtime_error("track_monocular expects HxWx3 uint8 BGR array");

        const int h = static_cast<int>(info.shape[0]);
        const int w = static_cast<int>(info.shape[1]);

        auto res = self.track_monocular(static_cast<std::uint8_t*>(info.ptr), w, h, ts_sec);

        py::array_t<double> pose({4,4});
        // copy res.first (16 doubles) into pose
        std::copy(res.first.begin(), res.first.end(),
                  static_cast<double*>(pose.mutable_data()));

        return py::make_tuple(pose, res.second);
      },
      py::arg("frame_bgr_uint8"),
      py::arg("timestamp_s"))
    .def("reset",    &SlamSystemCxx::reset)
    .def("shutdown", &SlamSystemCxx::shutdown);
}
