#pragma once

#include <algorithm>
#include <cmath>

namespace sb {
constexpr double pi = 3.141592653589793;
inline double hertz(int note) { return 440.0 * std::exp2((note - 69) / 12.0); }

struct Wire {
    int note = 40, material = 0;
    float gauge = 46;

    double diameter() const { return gauge * 0.0000254; }
    bool wound() const { return (material & 1) != 0; }
    bool nylon() const { return material >= 2; }

    double coreDiameter() const {
        return diameter() * (wound() ? (nylon() ? .62 : .46) : 1.0);
    }

    double massPerLength() const {
        const auto core = coreDiameter();
        const auto outer = diameter();
        const auto coreDensity = nylon() ? 1140.0 : 7850.0;
        const auto wrapDensity = nylon() ? 8900.0 : 8500.0;
        // The winding does not fill the annulus around the core completely.
        return pi * .25 * (coreDensity * core * core + .75 * wrapDensity * (outer * outer - core * core));
    }

    double axialRigidity() const {
        const auto core = coreDiameter();
        return pi * .25 * core * core * (nylon() ? 3.3e9 : 200.e9);
    }

    double flexuralRigidity() const {
        const auto core = coreDiameter();
        return axialRigidity() * core * core / 16.0;
    }
};

struct FixedString {
    double length, massPerLength, tension, flexuralRigidity;

    static FixedString tuned(const Wire& wire,double length,double fundamental) {
        const auto mu = wire.massPerLength();
        const auto rigidity = wire.flexuralRigidity();
        const auto speed = 2.0 * fundamental * length;
        const auto k = pi / length;
        return {length,mu,std::max(.01,mu * speed * speed - rigidity * k * k),rigidity};
    }

    double modalMass() const { return .5 * massPerLength * length; }
    double waveNumber(double order) const { return order * pi / length; }
    double modalStiffness(double order) const {
        const auto k = waveNumber(order);
        return .5 * length * k * k * (tension + flexuralRigidity * k * k);
    }
    double angularFrequency(double order) const { return std::sqrt(modalStiffness(order) / modalMass()); }
    double saddleForceWeight(double order) const {
        const auto k = waveNumber(order);
        return k * (tension + flexuralRigidity * k * k);
    }
    static double pluckCoefficient(double order,double at,double depth) {
        return 2.0 * depth * std::sin(pi * order * at) / (pi * pi * order * order * at * (1.0 - at));
    }
};
}
