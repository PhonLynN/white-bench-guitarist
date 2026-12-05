#include "FingeringModel.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace vg::performance;
constexpr std::array tuning{40, 45, 50, 55, 59, 64};
constexpr FretboardLimits limits{};

struct Hits {
    std::size_t total = 0, correct = 0, ambiguous = 0, ambiguousCorrect = 0;

    void record(std::span<const ScoreNote> score, std::span<const std::size_t> truth,
                std::span<const StringPosition> predicted) {
        for (std::size_t i = 0; i < score.size(); ++i) {
            const auto p = score[i].pitch;
            const bool multiple = std::ranges::count_if(tuning, [p](int o) {
                return o <= p && p <= o + limits.highestFret;
            }) > 1;
            const bool hit = truth[i] == predicted[i].string;
            ++total;
            correct += hit;
            ambiguous += multiple;
            ambiguousCorrect += multiple && hit;
        }
    }
};

void audit(const std::filesystem::path& path) {
    std::ifstream input(path);
    detail::FingeringWeights weights{}, baseline{};
    // Both decoders use the same search and playability constraints.
    baseline[0] = -1.;
    baseline[17] = -.25;
    baseline[18] = -.32;
    for (auto& weight : weights) {
        if (!(input >> weight)) throw std::runtime_error("Incomplete model weights");
    }
    Hits learned, heuristic;
    std::size_t cases = 0, both = 0, modelSolved = 0, baselineSolved = 0, sourceNotes = 0;
    std::size_t rejectedSpanOnly = 0, rejectedWithPlayableReference = 0;
    std::string name;
    std::size_t count;
    while (input >> name >> count) {
        std::vector<ScoreNote> notes(count);
        std::vector<std::size_t> target(count);
        for (std::size_t i = 0; i < count; ++i) {
            auto& note = notes[i];
            if (!(input >> note.onset >> note.release >> note.pitch >> target[i]) || target[i] >= tuning.size())
                throw std::runtime_error("Incomplete audit note");
        }
        ++cases;
        sourceNotes += count;
        const auto a = detail::decodeFingering(notes, tuning, limits, weights);
        const auto b = detail::decodeFingering(notes, tuning, limits, baseline);
        modelSolved += a.has_value();
        baselineSolved += b.has_value();
        if (!a) {
            auto wider = limits;
            wider.maximumFretSpan = limits.scaleLength;
            rejectedSpanOnly += detail::decodeFingering(notes, tuning, wider, weights).has_value();
            auto marked = notes;
            for (std::size_t i = 0; i < count; ++i) marked[i].forcedString = target[i];
            rejectedWithPlayableReference += detail::decodeFingering(marked, tuning, limits, weights).has_value();
        }
        if (a && b) {
            ++both;
            learned.record(notes, target, *a);
            heuristic.record(notes, target, *b);
        }
    }
    if (!both) throw std::runtime_error("No shared solved takes");
    // Numeric fields keep results easy to aggregate across independently held-out players.
    std::cout << path.stem().string() << ',' << cases << ',' << sourceNotes << ','
              << modelSolved << ',' << baselineSolved << ',' << both << ',' << learned.total << ','
              << learned.correct << ',' << heuristic.correct << ',' << learned.ambiguous << ','
              << learned.ambiguousCorrect << ',' << heuristic.ambiguousCorrect << ','
              << rejectedSpanOnly << ',' << rejectedWithPlayableReference << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    try {
        std::cout << "fold,takes,source_notes,model_solved,baseline_solved,paired_takes,paired_notes,"
                     "model_match,baseline_match,paired_ambiguous,model_ambiguous_match,baseline_ambiguous_match,"
                     "rejected_resolved_with_wider_span,rejected_with_playable_reference\n";
        for (int i = 1; i < argc; ++i) audit(argv[i]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
