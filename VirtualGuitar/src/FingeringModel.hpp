#pragma once

#include "vg/Performance.hpp"

namespace vg::performance::detail {

using FingeringWeights = std::array<double, 23>;

// The training auditor uses the same decoder with held-out weights.
std::optional<std::vector<StringPosition>> decodeFingering(
    std::span<const ScoreNote> notes, std::span<const int> tuning, FretboardLimits limits,
    const FingeringWeights& weights);

}  // namespace vg::performance::detail
