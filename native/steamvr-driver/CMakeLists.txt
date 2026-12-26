cmake_minimum_required(VERSION 3.16)
project(driver_mediapipe_vr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Expects OpenVR SDK headers & lib (set -DOPENVR_SDK_DIR=path/to/openvr or place openvr in third_party/openvr)
set(OPENVR_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openvr" CACHE PATH "Path to Valve OpenVR SDK")

add_library(driver_mediapipe_vr SHARED
    src/driver_mediapipe_vr.cpp
    src/shared_state.h
)

target_include_directories(driver_mediapipe_vr PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPENVR_SDK_DIR}/headers"
)

set_target_properties(driver_mediapipe_vr PROPERTIES
    PREFIX ""
    OUTPUT_NAME "driver_mediapipe_vr"
    # $<1:...> stops MSVC multi-config generators from appending /Release
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/mediapipe_vr/bin/win64>"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/mediapipe_vr/bin/linux64"
)

if(MSVC)
    target_compile_definitions(driver_mediapipe_vr PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(driver_mediapipe_vr PRIVATE /utf-8)
    set_property(TARGET driver_mediapipe_vr PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
