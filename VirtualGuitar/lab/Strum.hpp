#pragma once

#include "vg/RightHand.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

struct LabStrum {
    static constexpr vg::ToolSpec pick{.00020, .00020, 1100, .37, {4.e6, 13, .18}, 0, .00016, 0, true};
    static constexpr double angle = -28 * std::numbers::pi / 180;
    static constexpr double pickX = .490;
    static constexpr double axialTravel = .044;
    static constexpr double nominalDepth = .000325;

    struct RestingWire {
        double across;
        double radius;
        double slope;
    };

    // Approximate the static string line from its sounding fret to its bridge.
    // Interpolation gives one continuous wrist trajectory across the string set.
    static std::vector<RestingWire> restingWires(std::span<const vg::StringSetup> setup,
                                                 std::span<const int> frets = {}) {
        if (!frets.empty() && frets.size() != setup.size())
            throw std::invalid_argument("Each string needs one fret when preparing the strum");
        std::vector<RestingWire> wires;
        wires.reserve(setup.size());
        for (std::size_t s = 0; s < setup.size(); ++s) {
            const auto& string = setup[s];
            const auto fret = frets.empty() ? 0 : frets[s];
            double slope = 0;
            if (fret > 0) {
                const auto& crown = string.frets.at(fret - 1);
                slope = crown.clearance / (string.wire.length - crown.x);
            }
            wires.push_back({string.origin.across + pickX * string.acrossSlope, string.wire.outerRadius, slope});
        }
        return wires;
    }

    // Hand::step differentiates these corrected goal positions into contact velocities.
    static void followWires(vg::ToolTarget& target, std::span<const RestingWire> wires, double scale) {
        if (wires.empty()) return;
        const auto hi = std::ranges::lower_bound(wires, target.position.across, {}, &RestingWire::across);
        const auto interpolate = [&](auto member) {
            if (hi == wires.begin()) return wires.front().*member;
            if (hi == wires.end()) return wires.back().*member;
            const auto& low = *(hi - 1);
            const auto phase = (target.position.across - low.across) / (hi->across - low.across);
            return std::lerp(low.*member, (*hi).*member, phase);
        };
        target.position.down += (scale - target.x) * interpolate(&RestingWire::slope)
                              - interpolate(&RestingWire::radius);
    }

    static vg::rightHand::Stroke profile(double from, double to, double start, double duration,
                                         double edgeStartAcross, double edgeEndAcross) {
        const auto acrossSpan = edgeEndAcross - edgeStartAcross;
        const auto alongPerAcross = axialTravel / acrossSpan;
        vg::rightHand::Stroke path{
            pickX + (from - edgeStartAcross) * alongPerAcross, from, to, -.0048,
            nominalDepth - pick.radius - pick.edgeHalfLength * std::abs(std::cos(angle)),
            {start, duration}, {start - .048, .027, duration + .025, .030}
        };
        path.fromAngle = path.toAngle = angle;
        path.axialTravel = (to - from) * alongPerAcross;
        return path;
    }
};
