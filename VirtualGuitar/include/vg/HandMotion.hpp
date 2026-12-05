#pragma once

#include <algorithm>
#include <cmath>

namespace vg::motion {

struct Ramp { double value, velocity; };
struct Interval { double start, duration; };
struct Envelope { double start, attack, hold, release; };

inline Ramp move(double time, double start, double duration, double from, double to) {
    if (duration <= 0) return {time < start ? from : to, 0};
    const auto phase = std::clamp((time - start) / duration, 0.0, 1.0);
    return {std::lerp(from, to, phase * phase * (3 - 2 * phase)),
            (to - from) * 6 * phase * (1 - phase) / duration};
}

inline Ramp move(double time, Interval interval, double from, double to) {
    return move(time, interval.start, interval.duration, from, to);
}

inline Ramp evenTravel(double time, double start, double duration, double from, double to, double edge = .010) {
    if (duration <= 0) return move(time, start, duration, from, to);
    if (edge <= 0) {
        const auto phase = std::clamp((time - start) / duration, 0., 1.);
        return {std::lerp(from, to, phase), phase > 0 && phase < 1 ? (to - from) / duration : 0};
    }
    edge = std::min(edge, duration * .5);
    const auto elapsed = std::clamp(time - start, 0.0, duration);
    const auto speed = (to - from) / (duration - edge);
    if (elapsed < edge) return {from + .5 * speed * elapsed * elapsed / edge, speed * elapsed / edge};
    const auto remaining = duration - elapsed;
    if (remaining < edge) return {to - .5 * speed * remaining * remaining / edge, speed * remaining / edge};
    return {from + speed * (elapsed - .5 * edge), speed};
}

inline Ramp pulse(double time, double start, double attack, double hold, double release) {
    if (time >= start + attack + hold)
        return move(time, start + attack + hold, release, 1, 0);
    return move(time, start, attack, 0, 1);
}

inline Ramp pulse(double time, Envelope timing) {
    return pulse(time, timing.start, timing.attack, timing.hold, timing.release);
}

}  // namespace vg::motion
