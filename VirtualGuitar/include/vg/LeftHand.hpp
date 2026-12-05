#pragma once

#include "vg/HandMotion.hpp"
#include "vg/String.hpp"

#include <optional>

namespace vg::leftHand {

struct Contact {
    double x, across, homeDown, contactDown;
    motion::Interval arrival;
    std::optional<motion::Interval> departure{};
};

// A finger can land on a fret or rest across several strings. ToolSpec supplies its pad geometry.
ToolTarget contact(double time, const Contact& profile);
ToolTarget land(double time, const Contact& profile, double poisedDown, motion::Interval approach);

struct HoldConfig {
    double newtons;
    double engagement = .045;
    double gain = .0035;
    double maximumSpeed = .014;
    double minimumTrim = -.00165;
    double maximumTrim = .0023;
};

class FretHold {
public:
    ToolTarget step(double time, const Contact& profile, double poisedDown, motion::Interval approach,
                    const HoldConfig& control, Vec2 stringReaction, double stepSeconds);

private:
    double trim_ = 0;
};

struct PullOff {
    motion::Interval across, lift;
    double sideTravel, homeDown;
};

ToolTarget pullOff(double time, ToolTarget finger, const PullOff& motion);

struct Slide {
    double fromX, toX, across;
    motion::Interval travel;
    motion::Envelope unload;
    double unloadDepth;
};

struct ContactHeight { double down, slope; };

template<class HeightAt>
ToolTarget slide(double time, const Slide& profile, HeightAt heightAt) {
    const auto along = motion::move(time, profile.travel, profile.fromX, profile.toX);
    const auto relief = motion::pulse(time, profile.unload);
    const auto height = heightAt(along.value);
    return {along.value, {height.down - profile.unloadDepth * relief.value, profile.across},
            {height.slope * along.velocity - profile.unloadDepth * relief.velocity, 0}, 0, 0, along.velocity};
}

struct BendConfig {
    double semitones;
    motion::Interval rise, returnMotion;
    double direction = -1;
    double feedbackGain = .004;
    double feedbackTime = .012;
    double maximumSpeed = .013;
    double minimumTrim = -.0015;
    double maximumTrim = .0025;
};

class Bend {
public:
    Bend(BendConfig config, double restingTension);
    void prepare(const StringSpec& wire, double x, double tension, double gripStiffness);
    motion::Ramp step(double time, double stepSeconds);
    void observe(double tension, double stepSeconds);
    double travel() const { return travel_; }

private:
    BendConfig config_;
    double ratio_, baseline_, sensed_, travel_ = 0, trim_ = 0;
};

}  // namespace vg::leftHand
