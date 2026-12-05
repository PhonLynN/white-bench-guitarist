#pragma once

#include "vg/HandMotion.hpp"
#include "vg/String.hpp"

#include <array>
#include <optional>

namespace vg::rightHand {

struct SweepCheckpoint {
    double elapsed;
    double across;
};

struct Stroke {
    double x, fromAcross, toAcross, homeDown, playingDown;
    motion::Interval sweep;
    motion::Envelope depth;
    std::optional<double> edgeTime{};
    motion::Interval turn{};
    double fromAngle = 0, toAngle = 0;
    double depthTilt = 0;
    double backswing = 0;
    motion::Interval backswingMotion{};
    // Signed along-string travel from fromAcross to toAcross, in metres.
    double axialTravel = 0;
    // Optional position on the same continuous sweep, measured in seconds from its start.
    std::optional<SweepCheckpoint> checkpoint{};
    // First and last sounding wires plus three points between them.
    std::optional<std::array<SweepCheckpoint, 5>> sweepPath{};
};

// Time is in seconds, position in metres, and angle in radians. Use the endpoints
// and ToolSpec to drive a point pluck or a multi-string stroke in either direction.
ToolTarget stroke(double time, const Stroke& profile);

}  // namespace vg::rightHand
