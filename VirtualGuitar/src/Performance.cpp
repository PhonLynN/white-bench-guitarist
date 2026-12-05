#include "vg/Performance.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numbers>
#include <stdexcept>

namespace vg::performance {
namespace {

#include "StrumTimingModel.inc"
#include "PhraseTimingModel.inc"

double uniform(std::uint64_t& seed) {
    seed += 0x9e3779b97f4a7c15ULL;
    auto number = seed;
    number = (number ^ (number >> 30)) * 0xbf58476d1ce4e5b9ULL;
    number = (number ^ (number >> 27)) * 0x94d049bb133111ebULL;
    number ^= number >> 31;
    return (static_cast<double>(number >> 12) + .5) / 0x1p52;
}

template<std::size_t Count>
std::array<double, Count> normalSamples(std::uint64_t seed) {
    std::array<double, Count> samples{};
    for (auto& sample : samples) {
        const auto radius = std::sqrt(-2 * std::log(uniform(seed)));
        sample = std::clamp(radius * std::cos(2 * std::numbers::pi * uniform(seed)), -2.5, 2.5);
    }
    return samples;
}

std::array<double, 3> accumulateIntervals(std::array<double, 3> ratios) {
    double total = 1.;
    for (auto& ratio : ratios) {
        ratio = std::exp(std::clamp(ratio, -3., 3.));
        total += ratio;
    }
    double elapsed = 0.;
    for (auto& ratio : ratios) {
        elapsed += ratio / total;
        ratio = elapsed;
    }
    return ratios;
}

std::array<double, 4> timingFeatures(const StrumIntent& intent, bool up) {
    const auto span = static_cast<double>(std::clamp(intent.stringIntervals, 2u, 5u)) - 3.;
    return {1., span, up ? 1. : 0., up ? span : 0.};
}

bool continuousControls(const rightHand::Stroke& path) {
    const auto& depth = path.depth;
    const std::array controls{path.x, path.fromAcross, path.toAcross, path.homeDown, path.playingDown,
        path.sweep.start, path.sweep.duration, depth.start, depth.attack, depth.hold, depth.release,
        path.turn.start, path.turn.duration, path.fromAngle, path.toAngle, path.depthTilt,
        path.backswing, path.backswingMotion.start, path.backswingMotion.duration, path.axialTravel};
    return std::ranges::all_of(controls, [](double value) { return std::isfinite(value); })
           && path.sweep.duration > 0 && depth.attack > 0 && depth.hold >= 0 && depth.release > 0
           && (path.turn.duration > 0 || (path.turn.duration == 0 && path.fromAngle == path.toAngle))
           && (path.backswing == 0 || (path.backswingMotion.duration > 0
               && path.backswingMotion.start + path.backswingMotion.duration <= path.sweep.start));
}

std::array<double, 3> boundedQuarters(const StrumIntent& intent, std::array<double, 3> means,
                                     std::array<double, 3> sampled) {
    const auto center = accumulateIntervals(means);
    const auto varied = accumulateIntervals(sampled);
    double largest = 0.;
    for (std::size_t i = 0; i < center.size(); ++i)
        largest = std::max(largest, std::abs(varied[i] - center[i]));
    if (largest == 0) return center;
    const auto deviation = largest * intent.duration;
    const auto blend = std::clamp(intent.variation, 0., 1.) *
                       std::min(1., intent.maximumTimingDeviation / deviation);
    auto result = center;
    for (std::size_t i = 0; i < center.size(); ++i) result[i] = std::lerp(center[i], varied[i], blend);
    return result;
}

std::array<double, 3> quarterTimes(const StrumIntent& intent, bool up) {
    const auto features = timingFeatures(intent, up);
    const auto z = normalSamples<3>(intent.seed);
    const auto& noise = timingNoise[up];
    std::array<double, 3> means{}, sampled{};
    std::size_t term = 0;
    for (std::size_t i = 0; i < means.size(); ++i) {
        for (std::size_t f = 0; f < features.size(); ++f) means[i] += features[f] * timingWeights[f][i];
        sampled[i] = means[i];
        for (std::size_t j = 0; j <= i; ++j) sampled[i] += noise[term++] * z[j];
    }
    return boundedQuarters(intent, means, sampled);
}

std::optional<rightHand::Stroke> pathWithTimes(rightHand::Stroke geometry, const StrumIntent& intent,
                                              const std::array<double, 3>& times) {
    const auto range = intent.lastAcross - intent.firstAcross;
    if (!(std::isfinite(intent.firstTime) && std::isfinite(intent.variation) &&
          std::isfinite(intent.maximumTimingDeviation) && intent.maximumTimingDeviation >= 0 &&
          std::isfinite(intent.duration) && intent.duration > 0 &&
          std::isfinite(range) && range != 0 && intent.stringIntervals >= 2)) return {};

    const auto before = (intent.firstAcross - (geometry.fromAcross - geometry.backswing)) / range;
    const auto after = (geometry.toAcross - intent.lastAcross) / range;
    if (!(std::isfinite(before) && before > 0 && std::isfinite(after) && after > 0)) return {};

    const auto lead = before * intent.duration;
    const auto tail = after * intent.duration;
    const auto duration = lead + intent.duration + tail;
    if (!std::isfinite(duration) || !std::isfinite(intent.firstTime - lead)) return {};
    geometry.sweep = {intent.firstTime - lead, duration};
    geometry.sweepPath = std::array<rightHand::SweepCheckpoint, 5>{
        rightHand::SweepCheckpoint{lead, intent.firstAcross},
        {lead + times[0] * intent.duration, std::lerp(intent.firstAcross, intent.lastAcross, .25)},
        {lead + times[1] * intent.duration, std::lerp(intent.firstAcross, intent.lastAcross, .50)},
        {lead + times[2] * intent.duration, std::lerp(intent.firstAcross, intent.lastAcross, .75)},
        {lead + intent.duration, intent.lastAcross},
    };
    return geometry;
}

}  // namespace

std::optional<rightHand::Stroke> planStrum(rightHand::Stroke geometry, const StrumIntent& intent) {
    return pathWithTimes(geometry, intent, quarterTimes(intent, intent.lastAcross < intent.firstAcross));
}

PickPhrase::PickPhrase(std::span<const PhraseStrum> events) {
    if (events.empty()) throw std::invalid_argument("A pick phrase needs at least one stroke");
    std::array<double, 4> state{};
    double previous = 0.;
    strokes_.reserve(events.size());
    for (const auto& event : events) {
        auto intent = event.intent;
        const auto& original = event.geometry;
        if (!(std::isfinite(intent.firstTime) && std::isfinite(intent.duration) && intent.duration > 0 &&
              std::isfinite(intent.variation) && std::isfinite(event.maximumDurationDeviation) &&
              event.maximumDurationDeviation >= 0 && continuousControls(original) &&
              (strokes_.empty() || intent.firstTime > previous)))
            throw std::invalid_argument("Invalid pick phrase intent");

        const auto innovations = normalSamples<4>(intent.seed ^ (strokes_.size() * 0x9e3779b97f4a7c15ULL));
        const auto gap = intent.firstTime - previous;
        // The training pairs track consecutive strums. An idle gap starts a fresh gesture.
        const bool carry = !strokes_.empty() && gap <= .75;
        for (std::size_t i = 0; i < state.size(); ++i) {
            const auto memory = carry ? phraseTimingMemory[i] : 0.;
            state[i] = memory * state[i] + std::sqrt(1. - memory * memory) * innovations[i];
        }
        previous = intent.firstTime;
        const auto up = intent.lastAcross < intent.firstAcross;
        const auto features = timingFeatures(intent, up);
        const auto& factor = phraseTimingNoise[up];
        std::array<double, 4> residual{};
        std::size_t term = 0;
        for (std::size_t i = 0; i < residual.size(); ++i)
            for (std::size_t j = 0; j <= i; ++j) residual[i] += factor[term++] * state[j];

        // Inference controls the deviation around a user-specified duration.
        // The absolute acoustic-corpus duration is not used as a tempo target.
        const auto variation = std::clamp(intent.variation, 0., 1.);
        const auto limit = std::min(event.maximumDurationDeviation, .40 * intent.duration);
        // Compress the tails smoothly so repeats don't pile up at the two limits.
        intent.duration += limit * std::tanh(variation * residual[0] / factor[0]);
        std::array<double, 3> means{}, sampled{};
        for (std::size_t i = 0; i < means.size(); ++i) {
            for (std::size_t f = 0; f < features.size(); ++f) means[i] += features[f] * phraseTimingWeights[f][i + 1];
            sampled[i] = means[i] + residual[i + 1];
        }
        auto path = pathWithTimes(original, intent, boundedQuarters(intent, means, sampled));
        if (!path) throw std::invalid_argument("Invalid pick path in phrase");
        const auto shift = path->sweep.start - original.sweep.start;
        const auto durationDelta = path->sweep.duration - original.sweep.duration;
        path->depth.start += shift;
        path->depth.hold = std::max(0., path->depth.hold + durationDelta);
        if (path->turn.duration > 0) path->turn.start += shift;
        else path->turn.start = path->sweep.start;
        path->backswingMotion.start += shift;
        const auto begin = std::min({path->sweep.start, path->depth.start, path->turn.start,
                                     path->backswing != 0 ? path->backswingMotion.start : path->sweep.start});
        const auto end = std::max({path->sweep.start + path->sweep.duration, path->turn.start + path->turn.duration,
                                  path->depth.start + path->depth.attack + path->depth.hold + path->depth.release});
        if (!(std::isfinite(begin) && std::isfinite(end) && end > begin &&
              (strokes_.empty() || begin > strokes_.back().end)))
            throw std::invalid_argument("Pick phrase strokes need time for recovery");
        strokes_.push_back({*path, begin, end});
    }
}

ToolTarget PickPhrase::at(double time) const {
    const auto next = std::ranges::upper_bound(strokes_, time, {}, &Stroke::begin);
    if (next == strokes_.begin()) return rightHand::stroke(next->begin, next->path);
    const auto& last = *std::prev(next);
    if (time <= last.end) return rightHand::stroke(time, last.path);
    const auto from = rightHand::stroke(last.end, last.path);
    if (next == strokes_.end()) return from;

    const auto to = rightHand::stroke(next->begin, next->path);
    const auto phase = motion::move(time, last.end, next->begin - last.end, 0., 1.);
    const auto traverse = to.position - from.position;
    const auto along = to.x - from.x;
    const auto angle = std::remainder(to.edgeAngle - from.edgeAngle, 2. * std::numbers::pi);
    return {from.x + along * phase.value, from.position + traverse * phase.value, traverse * phase.velocity,
            from.edgeAngle + angle * phase.value, angle * phase.velocity, along * phase.velocity};
}

}  // namespace vg::performance
