#include "FingeringModel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <tuple>
#include <utility>

namespace vg::performance {
namespace {

using detail::FingeringWeights;
#include "FingeringModel.inc"

constexpr auto empty = std::numeric_limits<std::size_t>::max();
constexpr double chordWindow = .018;
constexpr double restGap = .75;

struct Context {
    double chord, rank, before, after;
};

struct Group {
    std::size_t begin, end;
    double onset, lowest, highest, average;
};

struct Link {
    StringPosition position;
    std::size_t parent;
};

struct Candidate {
    std::vector<std::size_t> sounding;
    Link link;
    double score;
};

double coordinate(int fret, double scale) {
    return scale * (1. - std::exp2(-fret / 12.));
}

std::vector<Context> scoreContext(std::span<const ScoreNote> notes) {
    std::vector<Group> groups;
    for (std::size_t start = 0; start < notes.size();) {
        const auto onset = notes[start].onset;
        double lowest = notes[start].pitch, highest = lowest, sum = 0.;
        auto end = start;
        while (end < notes.size() && notes[end].onset <= onset + chordWindow) {
            const double pitch = notes[end++].pitch;
            lowest = std::min(lowest, pitch);
            highest = std::max(highest, pitch);
            sum += pitch;
        }
        groups.push_back({start, end, onset, lowest, highest, sum / (end - start)});
        start = end;
    }
    std::vector<Context> result;
    result.reserve(notes.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        const auto& group = groups[g];
        const auto* prev = g && group.onset - groups[g - 1].onset <= restGap ? &groups[g - 1] : nullptr;
        const auto* next = g + 1 < groups.size() && groups[g + 1].onset - group.onset <= restGap
            ? &groups[g + 1] : nullptr;
        for (auto i = group.begin; i < group.end; ++i) {
            const auto p = notes[i].pitch;
            result.push_back({(group.end - group.begin - 1) / 5.,
                (p - group.lowest) / std::max(1., group.highest - group.lowest),
                prev ? prev->average - p : 0., next ? next->average - p : 0.});
        }
    }
    return result;
}

double score(const FingeringWeights& weights, const ScoreNote& note, const Context& context,
             StringPosition position, std::size_t wireCount, const ScoreNote* previous,
             StringPosition from, double scale) {
    const auto f = position.fret / 12.;
    const auto range = static_cast<double>(std::max<std::size_t>(1, wireCount - 1));
    const auto s = position.string / range;
    const auto open = position.fret == 0 ? 1. : 0.;
    const auto d = std::min((note.release - note.onset) / .40, 2.);
    const auto p = (note.pitch - 60) / 12.;
    const auto chord = context.chord;
    FingeringWeights features{
        f, f*f, open, position.fret <= 4 ? 1. : 0.,
        s, s*s, s*p, s*std::clamp(context.before/12., -2., 2.), s*std::clamp(context.after/12., -2., 2.),
        chord*s, chord*std::abs(s-context.rank), chord*f, chord*open, open*d, s*d
    };
    if (previous && note.onset - previous->onset <= restGap) {
        const auto elapsed = note.onset - previous->onset;
        const auto faster = std::clamp((.26 - elapsed) / .25, 0., 1.);
        const auto delta = std::abs(s - from.string / range);
        const auto movement = position.fret && from.fret
            ? std::abs(coordinate(position.fret, scale) - coordinate(from.fret, scale)) / .08 : 0.;
        const bool same = position.string == from.string;
        features[15] = same;
        features[16] = delta;
        features[17] = movement;
        features[18] = movement * faster;
        features[19] = delta * faster;
        features[20] = same && note.pitch == previous->pitch;
        features[21] = position.fret && position.fret == from.fret;
        features[22] = open && from.fret == 0;
    }
    return std::inner_product(features.begin(), features.end(), weights.begin(), 0.);
}

bool fits(std::span<const ScoreNote> notes, std::span<const int> tuning,
          const std::vector<std::size_t>& sounding, FretboardLimits limits) {
    const auto fretAt = [&](std::size_t wire) {
        const auto n = sounding[wire];
        return n == empty ? -1 : notes[n].pitch - tuning[wire];
    };
    int low = limits.highestFret, high = 0, stopped = 0;
    for (std::size_t s = 0; s < sounding.size(); ++s) {
        const auto fret = fretAt(s);
        if (fret <= 0) continue;
        low = std::min(low, fret);
        high = std::max(high, fret);
        ++stopped;
    }
    if (stopped == 0) return true;
    if (coordinate(high, limits.scaleLength) - coordinate(low, limits.scaleLength) > limits.maximumFretSpan)
        return false;
    if (stopped <= 4) return true;

    // One finger can cover a contiguous barre. A sounding open string or a
    // lower stopped fret breaks that barre, even if the pitch set would fit.
    for (std::size_t start = 0; start < sounding.size(); ++start) {
        const auto fret = fretAt(start);
        if (fret <= 0) continue;
        int shared = 1;
        for (auto s = start + 1; s < sounding.size(); ++s) {
            const auto other = fretAt(s);
            if (other >= 0 && other < fret) break;
            if (other == fret && stopped - ++shared + 1 <= 4) return true;
        }
    }
    return false;
}

std::optional<std::vector<StringPosition>> search(std::span<const ScoreNote> notes, std::span<const int> tuning,
    FretboardLimits limits, const FingeringWeights& weights, std::span<const Context> context, std::size_t width) {
    std::vector<Link> history;
    std::vector<Candidate> beam{Candidate{std::vector<std::size_t>(tuning.size(), empty), {{}, empty}, 0.}};
    std::size_t priorHistory = empty;
    for (std::size_t n = 0; n < notes.size(); ++n) {
        const auto& note = notes[n];
        std::vector<StringPosition> positions;
        for (std::size_t s = 0; s < tuning.size(); ++s) {
            const auto fret = note.pitch - tuning[s];
            if (fret >= 0 && fret <= limits.highestFret && (!note.forcedString || s == *note.forcedString))
                positions.push_back({s, fret});
        }
        std::vector<Candidate> line;
        for (std::size_t b = 0; b < beam.size(); ++b) {
            const auto& parent = beam[b];
            auto active = parent.sounding;
            for (auto& held : active) {
                if (held != empty && notes[held].release <= note.onset) held = empty;
            }
            for (const auto position : positions) {
                const auto s = position.string;
                if (active[s] != empty) continue;
                active[s] = n;
                if (fits(notes, tuning, active, limits)) {
                    const auto cost = score(weights, note, context[n], position, tuning.size(),
                                            n ? &notes[n - 1] : nullptr, parent.link.position, limits.scaleLength);
                    line.push_back({active, {position, n ? priorHistory + b : empty}, parent.score + cost});
                }
                active[s] = empty;
            }
        }
        if (line.empty()) return {};
        std::ranges::sort(line, [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return std::tie(a.link.position.string, a.link.parent) < std::tie(b.link.position.string, b.link.parent);
        });
        beam.clear();
        priorHistory = history.size();
        std::set<std::vector<std::size_t>> seen;
        for (auto& candidate : line) {
            if (!seen.insert(candidate.sounding).second) continue;
            history.push_back(candidate.link);
            beam.push_back(std::move(candidate));
            if (beam.size() == width) break;
        }
    }
    std::vector<StringPosition> result(notes.size());
    auto link = priorHistory;
    for (auto pos = result.rbegin(); pos != result.rend(); ++pos) {
        *pos = history[link].position;
        link = history[link].parent;
    }
    return result;
}

}  // namespace

std::optional<std::vector<StringPosition>> detail::decodeFingering(
    std::span<const ScoreNote> notes, std::span<const int> tuning, FretboardLimits limits,
    const FingeringWeights& weights) {
    if (tuning.empty() || limits.highestFret < 0 || !(limits.scaleLength > 0 && std::isfinite(limits.scaleLength)) ||
        !(limits.maximumFretSpan > 0 && std::isfinite(limits.maximumFretSpan)) ||
        std::ranges::any_of(tuning, [](int pitch) { return pitch < 0 || pitch > 127; })) return {};
    for (const auto& n : notes) {
        if (!(std::isfinite(n.onset) && std::isfinite(n.release) && n.release > n.onset &&
              n.pitch >= 0 && n.pitch <= 127 && (!n.forcedString || *n.forcedString < tuning.size()))) return {};
    }
    if (notes.empty()) return std::vector<StringPosition>{};
    std::vector<std::size_t> order(notes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
        return std::tie(notes[a].onset, notes[a].pitch, a) < std::tie(notes[b].onset, notes[b].pitch, b);
    });
    std::vector<ScoreNote> ordered;
    ordered.reserve(notes.size());
    for (const auto i : order) ordered.push_back(notes[i]);
    const auto context = scoreContext(ordered);
    auto plan = search(ordered, tuning, limits, weights, context, 48);
    if (!plan) plan = search(ordered, tuning, limits, weights, context, 256);
    if (!plan) return {};
    std::vector<StringPosition> output(notes.size());
    for (std::size_t i = 0; i < order.size(); ++i) output[order[i]] = (*plan)[i];
    return output;
}

std::optional<std::vector<StringPosition>> planFingering(
    std::span<const ScoreNote> notes, std::span<const int> tuning, FretboardLimits limits) {
    return detail::decodeFingering(notes, tuning, limits, trainedFingeringWeights);
}

}  // namespace vg::performance
