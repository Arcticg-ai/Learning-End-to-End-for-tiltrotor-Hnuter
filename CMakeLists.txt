cmake_minimum_required(VERSION 3.18)
project(HnuterClosedLoop LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GZ REQUIRED IMPORTED_TARGET gz-sim8 gz-plugin2 eigen3 jsoncpp)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Extracted ONNX Runtime C++ distribution")
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h HINTS "${ONNXRUNTIME_ROOT}/include" REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)

function(hnuter_plugin target source)
  add_library(${target} SHARED "sim/src/${source}")
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE HNUTER_DIRECT_COMPARE)
  target_include_directories(${target} SYSTEM PRIVATE "${ONNXRUNTIME_INCLUDE}")
  target_link_libraries(${target} PRIVATE PkgConfig::GZ "${ONNXRUNTIME_LIBRARY}")
endfunction()

hnuter_plugin(HnuterMatchedTeacher matched_tracker.cpp)

option(BUILD_CAUSAL_TEACHER "Build the offline causal teacher plugin" OFF)
if(BUILD_CAUSAL_TEACHER)
  hnuter_plugin(CausalAirborneTeacher causal_airborne_teacher.cpp)
  target_compile_definitions(CausalAirborneTeacher PRIVATE HNUTER_TOTAL_WRENCH)
endif()
