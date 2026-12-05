#pragma once

#include "vg/Hand.hpp"
#include "vg/RightHand.hpp"

#include <cstdint>

namespace vg::performance {

struct StrumIntent {
    double firstAcross, lastAcross;
    unsigned stringIntervals;
    double firstTime, duration;
    double variation = 0;
    std::uint64_t seed = 0;
    double maximumTimingDeviation = .008; // Seconds from the deterministic path at each learned point.
};

// User time anchors in seconds. Duration spans the first and last target wire.
// Produces a continuous pick path. Physical contact timing is determined by Guitar.
std::optional<rightHand::Stroke> planStrum(rightHand::Stroke geometry, const StrumIntent& intent);

struct ScoreNote {
    double onset, release; // Seconds. The string remains occupied until release.
    int pitch;             // MIDI note number.
    std::optional<std::size_t> forcedString{};
};

struct FretboardLimits {
    int highestFret = 22;
    double scaleLength = .648;
    double maximumFretSpan = .115;
};

struct StringPosition {
    std::size_t string; // Zero is the first wire in the supplied tuning.
    int fret;
    bool operator==(const StringPosition&) const = default;
};

// Plans the supplied phrase and returns positions in the original input order.
// Note times and string overrides are hard constraints. An unavailable plan
// produces nullopt. This is intended for the score preparation thread.
std::optional<std::vector<StringPosition>> planFingering(
    std::span<const ScoreNote> notes, std::span<const int> tuning, FretboardLimits limits = {});

// Duration is the player/host target. These limits bound the model's variation
// around that target and the nominal timing within the sweep.
struct PhraseStrum {
    rightHand::Stroke geometry;
    StrumIntent intent;
    double maximumDurationDeviation = .008;
};

class PickPhrase {
public:
    explicit PickPhrase(std::span<const PhraseStrum> events);
    ToolTarget at(double time) const;

private:
    struct Stroke {
        rightHand::Stroke path;
        double begin, end;
    };
    std::vector<Stroke> strokes_;
};

// Fingering has already been resolved. A missing tip releases the corresponding
// finger. Times are in seconds and fingertip coordinates are in metres.
struct FrettingCue {
    double earliestMove, aimTime;
    HandPoint wrist;
    std::array<std::optional<HandPoint>, fingerCount> tips;
};

class FrettingPhrase {
public:
    explicit FrettingPhrase(std::span<const FrettingCue> cues);
    HandInput at(double time) const;

private:
    struct Move {
        HandPoint from, to, initialVelocity{};
        double start = 0, duration = 0, lift = 0;
        bool contact = false, endsInContact = false;
    };
    struct Position {
        HandPoint point, velocity;
        bool contact;
    };
    using Track = std::vector<Move>;
    static Position sample(const Track& track, double time);
    static void aim(Track& track, HandPoint to, bool contact, const FrettingCue& cue, bool wrist);
    std::array<Track, fingerCount> fingers_;
    Track wrist_;
};

}  // namespace vg::performance
