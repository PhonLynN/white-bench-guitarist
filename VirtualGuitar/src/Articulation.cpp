#include "vg/Articulation.hpp"

#include <stdexcept>

namespace vg {

void mutedStrum(double time, const rightHand::Stroke& pick, std::span<const leftHand::Contact> fingers,
                std::span<ToolTarget> targets) {
    if (targets.size() != fingers.size() + 1)
        throw std::invalid_argument("A muted strum needs a target for the pick and each finger");
    targets.front() = rightHand::stroke(time, pick);
    for (std::size_t i = 0; i < fingers.size(); ++i)
        targets[i + 1] = leftHand::contact(time, fingers[i]);
}

}  // namespace vg
