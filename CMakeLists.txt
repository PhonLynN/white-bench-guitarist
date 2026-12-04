cmake_minimum_required(VERSION 3.22)
project(VirtualGuitar LANGUAGES CXX)

add_library(virtual_guitar src/String.cpp src/Wire.cpp src/Pickup.cpp src/Telecaster.cpp)
target_include_directories(virtual_guitar PUBLIC include)
target_compile_features(virtual_guitar PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(virtual_guitar PRIVATE /W4 /permissive-)
else()
    target_compile_options(virtual_guitar PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(guitar_lab lab/main.cpp)
target_link_libraries(guitar_lab PRIVATE virtual_guitar)

enable_testing()
add_executable(string_tests tests/StringTests.cpp)
target_link_libraries(string_tests PRIVATE virtual_guitar)
add_test(NAME string_physics COMMAND string_tests)
