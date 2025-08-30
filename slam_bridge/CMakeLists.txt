cmake_minimum_required(VERSION 3.20)
project(slam_bridge LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Safety: nuke stale cache vars that caused your error ---
unset(DBoW2_INCLUDE_DIR CACHE)
unset(DBoW2_INCLUDE_DIRS CACHE)

option(BUILD_WITH_ORBSLAM3 "Link and call into ORB-SLAM3" ON)

find_package(pybind11 CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Development)
find_package(OpenCV CONFIG REQUIRED)

pybind11_add_module(slam_bridge
  src/slam_bridge.cpp
)
target_include_directories(slam_bridge PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# GLEW (extension loader for GL >= 1.1 functions)
find_package(GLEW CONFIG REQUIRED)
if(TARGET GLEW::GLEW)
  target_link_libraries(slam_bridge PRIVATE GLEW::GLEW)
elseif(TARGET glew::glew)
  target_link_libraries(slam_bridge PRIVATE glew::glew)
else()
  message(FATAL_ERROR "GLEW found but no known imported target (expected GLEW::GLEW or glew::glew).")
endif()

# Core OpenGL (on Windows this is opengl32)
find_package(OpenGL REQUIRED)
if(TARGET OpenGL::GL)
  target_link_libraries(slam_bridge PRIVATE OpenGL::GL)
endif()

# Require Pangolin from vcpkg and link it
find_package(Pangolin CONFIG REQUIRED)
target_link_libraries(slam_bridge PRIVATE ${Pangolin_LIBRARIES})

if(MSVC)
  target_compile_options(slam_bridge PRIVATE /permissive- /bigobj)
endif()

if(BUILD_WITH_ORBSLAM3)
  add_compile_definitions(SLAM_BRIDGE_WITH_ORBSLAM3=1)

  # ---- ORB-SLAM3 locations (you provide these on the cmake command) ----
  set(ORB_SLAM3_ROOT "" CACHE PATH "Path to ORB_SLAM3 repository root (contains include/ and Thirdparty/)")
  set(ORB_SLAM3_LIB  "" CACHE FILEPATH "Full path to ORB_SLAM3 library file (e.g., .../build-vcpkg/Release/ORB_SLAM3.lib)")

  # Find public headers (<root>/include/System.h)
  find_path(ORB_SLAM3_INCLUDE_DIR
    NAMES System.h
    HINTS ${ORB_SLAM3_ROOT}/include ${ORB_SLAM3_ROOT}
    PATH_SUFFIXES include
    NO_DEFAULT_PATH
  )
  if(NOT ORB_SLAM3_INCLUDE_DIR)
    find_path(ORB_SLAM3_INCLUDE_DIR NAMES System.h PATH_SUFFIXES include)
  endif()

  if(NOT ORB_SLAM3_INCLUDE_DIR OR NOT ORB_SLAM3_LIB)
    message(FATAL_ERROR
      "Could not find ORB_SLAM3. Pass -DORB_SLAM3_ROOT=<path> and -DORB_SLAM3_LIB=<file>.\n"
      "include: ${ORB_SLAM3_INCLUDE_DIR}\nlib: ${ORB_SLAM3_LIB}")
  endif()

  # Include BOTH the public headers and the repo root (for 'Thirdparty/...').
  target_include_directories(slam_bridge PRIVATE
    ${ORB_SLAM3_INCLUDE_DIR}
    ${ORB_SLAM3_ROOT}
    ${ORB_SLAM3_ROOT}/Thirdparty/Sophus
    ${ORB_SLAM3_ROOT}/include/CameraModels  
  )

  # ensure M_PI is defined across translation unit (needed by Pangolin headers)
  target_compile_definitions(slam_bridge PRIVATE _USE_MATH_DEFINES)

  # ---- Link OpenCV ----
  if(TARGET opencv_world)
    target_link_libraries(slam_bridge PRIVATE opencv_world)
  else()
    target_link_libraries(slam_bridge PRIVATE ${OpenCV_LIBS})
  endif()

  # ---- Link ORB-SLAM3 itself ----
  target_link_libraries(slam_bridge PRIVATE ${ORB_SLAM3_LIB})

  # ---- Optional: if your ORB_SLAM3.lib is static and needs deps, allow users to pass them ----
  set(DBOW2_LIB "" CACHE FILEPATH "Optional: path to DBoW2.lib (if needed for static ORB_SLAM3 builds)")
  set(G2O_LIB   "" CACHE FILEPATH "Optional: path to g2o.lib (if needed for static ORB_SLAM3 builds)")
  if(DBOW2_LIB)
    target_link_libraries(slam_bridge PRIVATE ${DBOW2_LIB})
  endif()
  if(G2O_LIB)
    target_link_libraries(slam_bridge PRIVATE ${G2O_LIB})
  endif()

endif()
