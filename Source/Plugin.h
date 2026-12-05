
#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include "Engine.h"
#include "PerformanceIndicators.h"

class Processor : public juce::AudioProcessor {
public:
    enum Param { attack, decay, sustain, release, gain, variation, position, hardness, mute, playing,
                 direction, body, bridge, pickup, sensor, mix, coupling, scale, velocity, bendRange, wireStart,
                 naturalLength = wireStart+18, manualDampLength, noteEnd, pickupLevel,
                 pickup2, sensor2, pickupLevel2, pickup3, sensor3, pickupLevel3, keyswitchStart,
                 legacyStringModel=keyswitchStart+static_cast<int>(sb::KeyArticulation::count), velocityCurve,pickupSelector,paramCount };
    static constexpr int firstArticulation=static_cast<int>(sb::KeyArticulation::damp);
    static constexpr std::array<int,sb::pickupCount> pickupTypes { pickup,pickup2,pickup3 };
    static constexpr std::array<int,sb::pickupCount> pickupPositions { sensor,sensor2,sensor3 };
    static constexpr std::array<int,sb::pickupCount> pickupLevels { pickupLevel,pickupLevel2,pickupLevel3 };
    static constexpr int firstKeyswitchNote=21, lastKeyswitchNote=108;
    Processor();
    void prepareToPlay(double,int) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout&) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Guitar Bench"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return std::max(value(naturalLength),value(manualDampLength))*.001 + 0.5; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int,const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override;
    void setStateInformation(const void*,int) override;
    void queueNote(int note,bool down,int onString = -1);
    void allOff();
    void applyPreset(int);
    float value(int i) const { return raw[static_cast<size_t>(i)]->load(std::memory_order_relaxed); }
    int keyswitchFor(int note) const;
    bool readIndicators(sb::PerformanceIndicators::Frame&) const;
    void setValue(int,float);
    static juce::String id(int);
    static juce::StringArray options(int);
    juce::AudioProcessorValueTreeState state;
    std::array<std::atomic<int>,6> active {};
    std::array<std::atomic<int>,3> activeArticulations {};
    std::atomic<float> output {0};
    std::atomic<int> preset {2};
private:
    struct Message { int note = 0, string = -1; bool down = false; };
    juce::AbstractFifo fifo {512};
    std::array<Message,512> messages {};
    std::atomic<bool> panic {false};
    std::array<std::atomic<float>*,paramCount> raw {};
    std::array<std::array<bool,128>,18> switchNotes {};
    sb::Engine model;
    sb::PerformanceIndicators indicators;
    sb::PerformanceIndicators::Frame lastIndicatorFrame{};
    std::array<std::atomic<std::uint32_t>,sb::count> indicatorFrame{};
    std::atomic<std::uint32_t> indicatorVersion{0};
    std::uint64_t sampleClock=0;
    double sampleRateForGrouping=48000.,groupSamples=3000.;
    void publishIndicators(const sb::PerformanceIndicators::Frame&);
    static juce::AudioProcessorValueTreeState::ParameterLayout layout();
    void handle(const juce::MidiMessage&);
    void noteEvent(int note,bool down,float velocity,int channel,int string=-1);
};

