#include "vg/Pickup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace vg {
namespace {

constexpr std::array apertureNodes{-2., -1., 0., 1., 2.};
constexpr std::array apertureWeights{.05449, .24420, .40262, .24420, .05449};

}  // namespace

PickupLoad::PickupLoad(CoilLoad spec, double rate) {
    if (rate <= 0 || spec.coilResistance <= 0 || spec.inductance <= 0 ||
        spec.windingCapacitance < 0 || spec.cableCapacitance < 0 ||
        spec.inputResistance <= 0 || spec.volumeResistance <= 0 ||
        spec.toneResistance < 0 || spec.toneCapacitance < 0)
        throw std::invalid_argument("Invalid pickup network");
    coilHistory_ = 2 * rate * spec.inductance;
    coilConductance_ = 1 / (spec.coilResistance + coilHistory_);
    capacitiveConductance_ = 2 * rate * (spec.windingCapacitance + spec.cableCapacitance);
    toneStep_ = spec.toneCapacitance > 0 ? 1 / (2 * rate * spec.toneCapacitance) : 0;
    toneConductance_ = toneStep_ > 0 ? 1 / (spec.toneResistance + toneStep_) : 0;
    outputImpedance_ = 1 / (coilConductance_ + capacitiveConductance_ + toneConductance_
                           + 1 / spec.inputResistance + 1 / spec.volumeResistance);
}

double PickupLoad::step(double inducedVoltage) {
    const auto source = coilConductance_ * (inducedVoltage + coilHistory_ * current_);
    const auto midpoint = outputImpedance_ *
                         (source + capacitiveConductance_ * output_ + toneConductance_ * toneVoltage_);
    current_ = 2 * (source - coilConductance_ * midpoint) - current_;
    toneVoltage_ += 2 * toneStep_ * toneConductance_ * (midpoint - toneVoltage_);
    output_ = 2 * midpoint - output_;
    return output_;
}

MagneticPickupSource::MagneticPickupSource(const Guitar& guitar, std::span<const PickupPole> poles, double rate,
                                           PickupCoverage coverage)
    : rate_(rate) {
    if (rate <= 0) throw std::invalid_argument("Invalid pickup sampling rate");
    if (poles.size() != guitar.stringCount()) throw std::invalid_argument("Provide one pole per string");
    probes_.reserve(poles.size());
    for (const auto& pole : poles) {
        if (pole.gap <= 0 || pole.radius <= 0 || pole.alongSpread <= 0 || pole.magneticWeight < 0)
            throw std::invalid_argument("Invalid pickup pole");
    }
    for (std::size_t i = 0; i < poles.size(); ++i) {
        Probe probe;
        probe.magneticAreaScale = guitar.string(i).magneticAreaScale();
        const bool useAdjacent = coverage == PickupCoverage::adjacentPoles;
        const auto first = useAdjacent && i > 0 ? i - 1 : i;
        const auto last = useAdjacent && i + 1 < poles.size() ? i + 1 : i;
        for (auto index = first; index <= last; ++index) {
            auto pole = poles[index];
            if (pole.magneticWeight == 0) continue;
            const auto offset = guitar.stringOrigin(i, pole.x) - guitar.stringOrigin(index, pole.x);
            pole.acrossOffset += offset.across;
            pole.gap -= offset.down;
            auto aperture = std::find_if(probe.apertures.begin(), probe.apertures.end(), [&](const Aperture& candidate) {
                return candidate.x == pole.x && candidate.spread == pole.alongSpread;
            });
            if (aperture == probe.apertures.end()) {
                probe.apertures.push_back({pole.x, pole.alongSpread, {}, {}});
                aperture = std::prev(probe.apertures.end());
                for (const auto node : apertureNodes)
                    aperture->taps.push_back(guitar.string(i).prepareDisplacementTap(pole.x + pole.alongSpread * node));
            }
            if (coverage == PickupCoverage::pairedPole) {
                aperture->poles.push_back(pole);
                continue;
            }
            // Integrate the lateral projection of a circular pole face. Preserve
            // its centered small-signal sensitivity at the reference distance.
            constexpr double referenceGap = .0025;
            const auto side = pole.radius / std::sqrt(2.);
            const auto centered = referenceGap * referenceGap + pole.radius * pole.radius;
            const auto sideSensitivity = std::pow(centered / (centered + side * side), 2.5);
            const auto weight = pole.magneticWeight / (.5 + .5 * sideSensitivity);
            auto sample = pole;
            sample.magneticWeight = .5 * weight;
            aperture->poles.push_back(sample);
            sample.magneticWeight = .25 * weight;
            sample.acrossOffset = pole.acrossOffset - side;
            aperture->poles.push_back(sample);
            sample.acrossOffset = pole.acrossOffset + side;
            aperture->poles.push_back(sample);
        }
        probe.previousFlux = linkedFlux(probe, guitar.string(i));
        probes_.push_back(std::move(probe));
    }
}

double MagneticPickupSource::flux(PickupPole pole, Vec2 displacement) {
    // A smooth near-field approximation. Sensitivity is normalized at the
    // reference gap, so pole height changes gain as well as nonlinearity.
    constexpr double referenceGap = .0025;
    constexpr double referenceRadius = .0023;
    constexpr double referenceSensitivity = .060;
    constexpr double squaredReference = referenceGap * referenceGap + referenceRadius * referenceRadius;
    const auto coefficient = referenceSensitivity * squaredReference * squaredReference *
                             std::sqrt(squaredReference) / (3 * referenceGap);
    const auto gap = std::max(.00020, pole.gap - displacement.down);
    const auto across = pole.acrossOffset + displacement.across;
    const auto distanceSquared = gap * gap + across * across + pole.radius * pole.radius;
    return -pole.magneticWeight * coefficient / (distanceSquared * std::sqrt(distanceSquared));
}

double MagneticPickupSource::linkedFlux(const Probe& probe, const String& string) {
    double linked = 0;
    for (const auto& aperture : probe.apertures) {
        for (std::size_t j = 0; j < apertureWeights.size(); ++j) {
            const auto displacement = string.displacement(aperture.taps[j]);
            for (const auto& pole : aperture.poles)
                linked += apertureWeights[j] * flux(pole, displacement);
        }
    }
    return linked;
}

double MagneticPickupSource::step(const Guitar& guitar, std::span<double> stringEmf) {
    if (!stringEmf.empty() && stringEmf.size() != probes_.size())
        throw std::invalid_argument("Provide one output slot per pickup pole");
    double induced = 0;
    for (std::size_t i = 0; i < probes_.size(); ++i) {
        auto& probe = probes_[i];
        const auto linked = linkedFlux(probe, guitar.string(i));
        const auto contribution = (probe.previousFlux - linked) * rate_ * probe.magneticAreaScale;
        probe.previousFlux = linked;
        if (!stringEmf.empty()) stringEmf[i] = contribution;
        induced += contribution;
    }
    return induced;
}

}  // namespace vg
