#pragma once

#include "vg/LeftHand.hpp"
#include "vg/RightHand.hpp"

namespace vg {

// Evaluate one stroke at the caller's time in seconds. Targets are ordered as
// pick first, then one tool for each muting contact. The caller supplies ToolSpecs.
void mutedStrum(double time, const rightHand::Stroke& pick, std::span<const leftHand::Contact> fingers,
                std::span<ToolTarget> targets);

}  // namespace vg
