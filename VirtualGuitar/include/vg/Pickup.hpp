#pragma once

#include "vg/String.hpp"

#include <span>
#include <vector>

namespace vg {

struct CoilLoad {
    double coilResistance = 6200;
    double inductance = 2.4;
    double windingCapacitance = 90.e-12;
    double cableCapacitance = 470.e-12;
    double inputResistance = 1.e6;
    double volumeResistance = 250.e3;
    double toneResistance = 250.e3;
    double toneCapacitance = 22.e-9;
};

class PickupLoad {
public:
    PickupLoad(CoilLoad spec, double rate);
    // The source voltage is the mean over this interval (the flux difference).
    double step(double inducedVoltage);

private:
    double coilHistory_, coilConductance_, capacitiveConductance_, toneConductance_, outputImpedance_, toneStep_;
    double current_ = 0, output_ = 0, toneVoltage_ = 0;
};

struct PickupPole {
    double x;
    double gap;
    double acrossOffset;
    double alongSpread;
    double radius;
    double magneticWeight = 1;
};

enum class PickupCoverage { pairedPole, adjacentPoles };

class MagneticPickupSource {
public:
    MagneticPickupSource(const Guitar& guitar, std::span<const PickupPole> poles, double rate,
                         PickupCoverage coverage = PickupCoverage::pairedPole);
    // Optionally report the per-string contributions before the circuit load.
    double step(const Guitar& guitar, std::span<double> stringEmf = {});

    static double flux(PickupPole pole, Vec2 displacement);

private:
    struct Aperture {
        double x, spread;
        std::vector<PickupPole> poles;
        std::vector<std::vector<double>> taps;
    };
    struct Probe {
        std::vector<Aperture> apertures;
        double previousFlux = 0;
        double magneticAreaScale = 1;
    };
    double rate_;
    std::vector<Probe> probes_;

    static double linkedFlux(const Probe& probe, const String& string);
};

class MagneticPickup {
public:
    MagneticPickup(const Guitar& guitar, std::span<const PickupPole> poles, CoilLoad load, double rate)
        : source_(guitar, poles, rate), load_(load, rate) {}

    double step(const Guitar& guitar) { return load_.step(source_.step(guitar)); }

private:
    MagneticPickupSource source_;
    PickupLoad load_;
};

}  // namespace vg
