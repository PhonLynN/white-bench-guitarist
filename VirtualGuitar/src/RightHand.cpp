#include "vg/RightHand.hpp"

#include <algorithm>

namespace vg::rightHand {
namespace {

motion::Ramp travel(double elapsed, double duration, double from, double to,
                    double fromSpeed, double toSpeed) {
    if (elapsed <= 0) return {from, fromSpeed};
    if (elapsed >= duration) return {to, toSpeed};
    const auto u = elapsed / duration;
    const auto oneMinusU = 1 - u;
    const auto smooth = motion::move(elapsed, 0, duration, from, to);
    return {smooth.value + duration * u * oneMinusU * (oneMinusU * fromSpeed - u * toSpeed),
            smooth.velocity + oneMinusU * (1 - 3 * u) * fromSpeed + u * (3 * u - 2) * toSpeed};
}

std::optional<motion::Ramp> followPath(double elapsed, const Stroke& profile, double from) {
    std::array<SweepCheckpoint, 7> points{};
    points.front() = {0, from};
    points.back() = {profile.sweep.duration, profile.toAcross};
    std::ranges::copy(*profile.sweepPath, points.begin() + 1);
    std::array<double, 6> speeds{};
    const auto direction = profile.toAcross - from;
    for (std::size_t i = 0; i < speeds.size(); ++i) {
        const auto dt = points[i + 1].elapsed - points[i].elapsed;
        const auto ds = points[i + 1].across - points[i].across;
        if (!(dt > 0 && ds * direction > 0)) return {};
        speeds[i] = ds / dt;
    }
    if (elapsed <= 0) return motion::Ramp{from, 0};
    if (elapsed >= profile.sweep.duration) return motion::Ramp{profile.toAcross, 0};

    const auto end = std::ranges::upper_bound(points, elapsed, {}, &SweepCheckpoint::elapsed);
    const auto index = static_cast<std::size_t>(end - points.begin() - 1);
    const auto& a = points[index];
    const auto& b = points[index + 1];
    const auto tangent = [&](std::size_t p) {
        if (p == 0 || p == speeds.size()) return 0.;
        return 2 / (1 / speeds[p - 1] + 1 / speeds[p]);
    };
    return travel(elapsed - a.elapsed, b.elapsed - a.elapsed, a.across, b.across,
                  tangent(index), tangent(index + 1));
}

motion::Ramp sweepAcross(double time, const Stroke& profile, double from) {
    if (time < profile.sweep.start && profile.backswing != 0)
        return motion::move(time, profile.backswingMotion, profile.fromAcross, from);
    if (profile.sweepPath) {
        if (const auto point = followPath(time - profile.sweep.start, profile, from)) return *point;
    }
    if (profile.checkpoint) {
        const auto [elapsed, across] = *profile.checkpoint;
        const auto remainder = profile.sweep.duration - elapsed;
        const auto first = across - from;
        const auto last = profile.toAcross - across;
        if (elapsed > 0 && remainder > 0 && first * last > 0) {
            const auto speed = 2 / (elapsed / first + remainder / last);
            const auto t = time - profile.sweep.start;
            if (t < elapsed) return travel(t, elapsed, from, across, 0, speed);
            return travel(t - elapsed, remainder, across, profile.toAcross, speed, 0);
        }
    }
    if (profile.edgeTime)
        return motion::evenTravel(time, profile.sweep.start, profile.sweep.duration, from, profile.toAcross,
                                  *profile.edgeTime);
    return motion::move(time, profile.sweep, from, profile.toAcross);
}

}  // namespace

ToolTarget stroke(double time, const Stroke& profile) {
    const auto from = profile.fromAcross - profile.backswing;
    const auto across = sweepAcross(time, profile, from);
    const auto angle = motion::move(time, profile.turn, profile.fromAngle, profile.toAngle);
    const auto depth = motion::pulse(time, profile.depth);
    auto height = profile.playingDown;
    const auto span = profile.toAcross - profile.fromAcross;
    const auto phase = span != 0 ? std::clamp((across.value - profile.fromAcross) / span, 0., 1.) : 0.;
    const auto phaseVelocity = phase > 0 && phase < 1 ? across.velocity / span : 0.;
    if (span != 0) height += profile.depthTilt * (phase - .5);
    const auto heightVelocity = profile.depthTilt * phaseVelocity;
    return {profile.x + profile.axialTravel * phase,
            {std::lerp(profile.homeDown, height, depth.value), across.value},
            {depth.velocity * (height - profile.homeDown) + depth.value * heightVelocity, across.velocity},
            angle.value, angle.velocity, profile.axialTravel * phaseVelocity};
}

}  // namespace vg::rightHand
