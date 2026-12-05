cmake_minimum_required(VERSION 3.22)
project(PerformanceTraining LANGUAGES CXX)

set(GUITAR_LIBRARY "${CMAKE_CURRENT_SOURCE_DIR}/../build/Release/virtual_guitar.lib"
    CACHE FILEPATH "Release build of the physical guitar library")
add_executable(sweep_samples SweepSamples.cpp)
target_compile_features(sweep_samples PRIVATE cxx_std_20)
target_include_directories(sweep_samples PRIVATE ../include)
target_link_libraries(sweep_samples PRIVATE "${GUITAR_LIBRARY}")
