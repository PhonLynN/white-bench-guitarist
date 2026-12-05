#include "vg/LeftHand.hpp"

#include <stdexcept>

namespace vg::leftHand {

ToolTarget contact(double time, const Contact& profile) {
    auto down = motion::move(time, profile.arrival, profile.homeDown, profile.contactDown);
    if (profile.departure && time >= profile.departure->start) {
        const auto releaseFrom = motion::move(profile.departure->start, profile.arrival,
                                              profile.homeDown, profile.contactDown);
        down = motion::move(time, *profile.departure, releaseFrom.value, profile.homeDown);
    }
    return {profile.x, {down.value, profile.across}, {down.velocity, 0}};
}

ToolTarget land(double time, const Contact& profile, double poisedDown, motion::Interval approach) {
    const auto approachAt = [&](double at) {
        if (at < profile.arrival.start) return motion::move(at, approach, profile.homeDown, poisedDown);
        return motion::move(at, profile.arrival, poisedDown, profile.contactDown);
    };
    auto down = approachAt(time);
    if (profile.departure && time >= profile.departure->start)
        down = motion::move(time, *profile.departure, approachAt(profile.departure->start).value, profile.homeDown);
    return {profile.x, {down.value, profile.across}, {down.velocity, 0}};
}

ToolTarget FretHold::step(double time, const Contact& profile, double poisedDown, motion::Interval approach,
                          const HoldConfig& control, Vec2 reaction, double stepSeconds) {
    const auto arrivalEnd = profile.arrival.start + profile.arrival.duration;
    if (time < arrivalEnd) {
        if (time < profile.arrival.start) trim_ = 0;
        return land(time, profile, poisedDown, approach);
    }
    if (profile.departure && time >= profile.departure->start) {
        const auto down = motion::move(time, *profile.departure, profile.contactDown + trim_, profile.homeDown);
        return {profile.x, {down.value, profile.across}, {down.velocity, 0}};
    }
    const auto engagement = motion::move(time, arrivalEnd, control.engagement, 0, 1).value;
    const auto error = control.newtons + reaction.down;
    const auto speed = engagement * std::clamp(control.gain * error, -control.maximumSpeed, control.maximumSpeed);
    const auto next = std::clamp(trim_ + speed * stepSeconds, control.minimumTrim, control.maximumTrim);
    const auto velocity = (next - trim_) / stepSeconds;
    trim_ = next;
    return {profile.x, {profile.contactDown + trim_, profile.across}, {velocity, 0}};
}

ToolTarget pullOff(double time, ToolTarget finger, const PullOff& profile) {
    const auto across = motion::move(time, profile.across, finger.position.across,
                                     finger.position.across + profile.sideTravel);
    const auto up = motion::move(time, profile.lift, finger.position.down, profile.homeDown);
    finger.position = {up.value, across.value};
    finger.velocity = {time >= profile.lift.start ? up.velocity : finger.velocity.down, across.velocity};
    return finger;
}

Bend::Bend(BendConfig config, double restingTension)
    : config_(config), ratio_(std::exp2(config.semitones / 6)), baseline_(restingTension), sensed_(restingTension) {}

void Bend::prepare(const StringSpec& wire, double x, double tension, double gripStiffness) {
    if (!(x > 0 && x < wire.length && tension > 0 && gripStiffness > 0 && wire.axialRigidity > 0 &&
          std::isfinite(ratio_) && ratio_ >= 1))
        throw std::invalid_argument("A bend needs a valid string, gripping point, stiffness and nonnegative interval");
    baseline_ = tension;
    trim_ = 0;
    // The triangle predicts string travel. The grip bends under the lateral load.
    const auto slopePerTravel = 1 / x + 1 / (wire.length - x);
    const auto extension = wire.length * tension * (ratio_ - 1) / wire.axialRigidity;
    const auto stringTravel = std::sqrt(2 * extension / slopePerTravel);
    const auto lateralLoad = tension * ratio_ * slopePerTravel * stringTravel;
    travel_ = stringTravel + lateralLoad / gripStiffness;
}

motion::Ramp Bend::step(double time, double stepSeconds) {
    const auto amount = time < config_.returnMotion.start ? motion::move(time, config_.rise, 0, 1)
                                                          : motion::move(time, config_.returnMotion, 1, 0);
    double velocity = 0;
    if (config_.semitones > 0 && time < config_.returnMotion.start && amount.value > .25) {
        const auto wanted = baseline_ * (1 + (ratio_ - 1) * amount.value * amount.value);
        const auto engagement = std::clamp((amount.value - .25) * 2, 0., 1.);
        const auto speed = engagement * std::clamp(config_.feedbackGain * (wanted - sensed_),
                                                    -config_.maximumSpeed, config_.maximumSpeed);
        const auto next = std::clamp(trim_ + stepSeconds * speed, config_.minimumTrim, config_.maximumTrim);
        velocity = (next - trim_) / stepSeconds;
        trim_ = next;
    }
    return {config_.direction * (travel_ + trim_) * amount.value,
            config_.direction * ((travel_ + trim_) * amount.velocity + velocity * amount.value)};
}

void Bend::observe(double tension, double stepSeconds) {
    sensed_ += (tension - sensed_) * (stepSeconds / config_.feedbackTime);
}

}  // namespace vg::leftHand
