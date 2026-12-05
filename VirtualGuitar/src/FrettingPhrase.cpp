#include "vg/Performance.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace vg::performance {
namespace {

constexpr double parkedHeight = -.010;

bool finite(HandPoint p) {
    return std::isfinite(p.x) && std::isfinite(p.down) && std::isfinite(p.across);
}

}  // namespace

FrettingPhrase::Position FrettingPhrase::sample(const Track& track, double time) {
    const auto next = std::ranges::upper_bound(track, time, {}, &Move::start);
    if (next == track.begin()) return {track.front().from, {}, false};
    const auto& move = *std::prev(next);
    if (time >= move.start + move.duration) return {move.to, {}, move.endsInContact};

    const auto u = (time - move.start) / move.duration;
    const auto v = 1. - u;
    const auto delta = move.to - move.from;
    auto point = move.from + delta * (u * u * (3. - 2. * u))
                           + move.initialVelocity * (move.duration * u * v * v);
    auto velocity = delta * (6. * u * v / move.duration) + move.initialVelocity * (v * (1. - 3. * u));
    point.down -= move.lift * (16. * u * u * v * v);
    velocity.down -= move.lift * (32. * u * v * (1. - 2. * u) / move.duration);
    return {point, velocity, move.contact};
}

void FrettingPhrase::aim(Track& track, HandPoint to, bool contact, const FrettingCue& cue, bool wrist) {
    const auto queued = track.back();
    const auto delta = to - queued.to;
    if (delta.dot(delta) == 0 && contact == queued.endsInContact) return;

    const auto durationFor = [wrist, contact](Position from, HandPoint goal) {
        const auto travel = goal - from.point;
        const auto along = std::abs(travel.x);
        const auto across = std::abs(travel.across);
        const auto down = std::abs(travel.down);
        if (wrist) return std::max(.018, 1.5 * std::sqrt(travel.dot(travel)) / .90);
        const auto lift = from.contact && contact ? std::min(.008, .14 * along + .52 * across) : 0.;
        return std::max({.024, 1.5 * along / .64, 1.5 * across / .48, 1.5 * down / .31 + lift / .28});
    };
    const auto wantDuration = durationFor({queued.to, {}, queued.endsInContact}, to);
    const auto start = std::max({cue.earliestMove, cue.aimTime - wantDuration, queued.start});
    const auto from = sample(track, start);
    const auto travel = to - from.point;
    const auto lift = from.contact && contact
        ? std::min(.008, .14 * std::abs(travel.x) + .52 * std::abs(travel.across)) : 0.;
    track.push_back({from.point, to, from.velocity, start, durationFor(from, to), lift,
                     from.contact || contact, contact});
}

FrettingPhrase::FrettingPhrase(std::span<const FrettingCue> cues) {
    if (cues.empty()) throw std::invalid_argument("A fretting phrase needs at least one cue");
    for (std::size_t i = 0; i < cues.size(); ++i) {
        const auto& cue = cues[i];
        if (!std::isfinite(cue.earliestMove) || !std::isfinite(cue.aimTime) || cue.aimTime < cue.earliestMove ||
            (i > 0 && cue.aimTime <= cues[i - 1].aimTime) || !finite(cue.wrist))
            throw std::invalid_argument("Invalid fretting cue times or wrist");
        for (const auto& tip : cue.tips) {
            if (tip && !finite(*tip)) throw std::invalid_argument("Invalid fretting fingertip");
        }
    }
    wrist_.push_back({cues.front().wrist, cues.front().wrist, {}, cues.front().earliestMove});
    for (std::size_t i = 0; i < fingerCount; ++i) {
        const auto cue = std::ranges::find_if(cues, [i](const auto& c) { return c.tips[i].has_value(); });
        if (cue == cues.end()) continue;
        auto rest = *cue->tips[i];
        rest.down = parkedHeight;
        fingers_[i].push_back({rest, rest, {}, cues.front().earliestMove});
    }
    for (const auto& cue : cues) {
        aim(wrist_, cue.wrist, false, cue, true);
        for (std::size_t i = 0; i < fingerCount; ++i) {
            auto& track = fingers_[i];
            if (track.empty()) continue;
            auto rest = track.back().to;
            rest.down = parkedHeight;
            aim(track, cue.tips[i].value_or(rest), cue.tips[i].has_value(), cue, false);
        }
    }
}

HandInput FrettingPhrase::at(double time) const {
    HandInput input{};
    input.pose.wrist = sample(wrist_, time).point;
    for (std::size_t i = 0; i < fingerCount; ++i) {
        if (fingers_[i].empty()) continue;
        const auto motion = sample(fingers_[i], time);
        input.fingers[i] = {motion.point, {}, motion.contact};
    }
    return input;
}

}  // namespace vg::performance
