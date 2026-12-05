#include "vg/Wire.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace vg {

StringSpec WireConstruction::make(double scale, double openFrequency) const {
    if (coreDiameter <= 0 || outsideDiameter < coreDiameter ||
        coreDensity <= 0 || windingDensity <= 0 || coreYoungModulus <= 0)
        throw std::invalid_argument("Invalid string construction");
    constexpr double pi = std::numbers::pi;
    const auto coreArea = pi * coreDiameter * coreDiameter / 4;
    const auto woundDiameter = (outsideDiameter - coreDiameter) * .5;
    auto density = coreDensity * coreArea;
    if (woundDiameter > 0) {
        const auto windingArea = pi * woundDiameter * woundDiameter / 4;
        const auto circumference = pi * (coreDiameter + woundDiameter);
        const auto helixLengthPerLength = std::hypot(circumference, woundDiameter) / woundDiameter;
        density += windingDensity * windingArea * helixLengthPerLength;
    }
    StringSpec spec;
    spec.length = scale;
    spec.openFrequency = openFrequency;
    spec.linearDensity = density;
    // Close-wound turns contribute mass. The core carries the load and is
    // the first approximation to stiffness when turns can slip.
    spec.axialRigidity = coreYoungModulus * coreArea;
    spec.bendingRigidity = spec.axialRigidity * coreDiameter * coreDiameter / 16;
    spec.outerRadius = outsideDiameter * .5;
    spec.windingPitch = woundDiameter;
    // Use the steel core as the first estimate of magnetically active area.
    // The existing pickup sensitivity is referenced to a plain .013-inch wire.
    constexpr double referenceDiameter = .013 * .0254;
    const auto coreRatio = coreDiameter / referenceDiameter;
    spec.magneticAreaScale = coreRatio * coreRatio;
    return spec;
}

}  // namespace vg
