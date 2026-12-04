#pragma once

#include "vg/String.hpp"

namespace vg {

struct WireConstruction {
    double outsideDiameter;
    double coreDiameter;
    double coreDensity = 7850;
    double windingDensity = 8000;
    double coreYoungModulus = 200.e9;

    StringSpec make(double scale, double openFrequency) const;
};

}  // namespace vg
