cmake_minimum_required(VERSION 3.22)
project(StringBench VERSION 0.2.0 LANGUAGES C CXX)

include(FetchContent)
FetchContent_Declare(JUCE
    URL https://codeload.github.com/juce-framework/JUCE/tar.gz/refs/tags/8.0.12
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(StringBench
    COMPANY_NAME "Guitar Bench"
    BUNDLE_ID com.stringbench.instrument
    PLUGIN_MANUFACTURER_CODE Sbch
    PLUGIN_CODE Strg
    FORMATS VST3 Standalone
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    VST3_CATEGORIES Instrument Synth
    PRODUCT_NAME "Guitar Bench")

target_sources(StringBench PRIVATE Source/Plugin.cpp Source/Editor.cpp)
target_compile_features(StringBench PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(StringBench PRIVATE /utf-8)
endif()
target_compile_definitions(StringBench PUBLIC
    JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(StringBench PRIVATE
    juce::juce_audio_utils juce::juce_audio_processors juce::juce_gui_basics
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)

set(STRING_BENCH_STANDALONE_DIRECTORY "${CMAKE_BINARY_DIR}/standalone" CACHE PATH
    "Release output directory for the standalone instrument")
set_target_properties(StringBench_Standalone PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${STRING_BENCH_STANDALONE_DIRECTORY}")

add_executable(StringBenchProbe Tests/EngineProbe.cpp)
target_compile_features(StringBenchProbe PRIVATE cxx_std_17)
target_include_directories(StringBenchProbe PRIVATE Source)


