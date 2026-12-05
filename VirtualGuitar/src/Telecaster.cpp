#include "vg/Telecaster.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vg {
namespace {

double taper(double knob) {
    // Approximate audio taper with ten percent of the track at half rotation.
    constexpr double exponent = 3.321928094887362;
    return std::pow(std::clamp(knob, 0., 1.), exponent);
}

bool validCoil(const TeleCoil& coil) {
    return coil.resistance > 0 && coil.inductance > 0 && coil.capacitance > 0;
}

}  // namespace

TeleCircuit::TeleCircuit(TeleWiring wiring, double sampleRate)
    : wiring_(wiring), jackCapConductance_(2 * sampleRate * wiring.cableCapacitance),
      toneStep_(1 / (2 * sampleRate * wiring.toneCapacitance)) {
    if (sampleRate <= 0 || !validCoil(wiring.bridge) || !validCoil(wiring.neck) ||
        wiring.volumeResistance <= 0 || wiring.toneResistance <= 0 ||
        wiring.toneCapacitance <= 0 || wiring.cableCapacitance <= 0 || wiring.inputResistance <= 0)
        throw std::invalid_argument("Invalid Telecaster wiring parameters");
    const auto prepare = [sampleRate](TeleCoil coil) {
        const auto history = 2 * sampleRate * coil.inductance;
        return CoilState{history, 1 / (coil.resistance + history), 2 * sampleRate * coil.capacitance};
    };
    coils_ = {prepare(wiring.bridge), prepare(wiring.neck)};
}

double TeleCircuit::CoilState::source(double emf) const {
    return seriesConductance * (emf + inductorHistory * current) + capacitanceConductance * voltage;
}

double TeleCircuit::CoilState::conductance() const {
    return seriesConductance + capacitanceConductance;
}

void TeleCircuit::CoilState::advance(double emf, double midpointVoltage) {
    const auto midpointCurrent = seriesConductance * (emf + inductorHistory * current - midpointVoltage);
    current = 2 * midpointCurrent - current;
    voltage = 2 * midpointVoltage - voltage;
}

double TeleCircuit::step(double bridgeEmf, double neckEmf, TeleControls controls) {
    const std::array emf{bridgeEmf, neckEmf};
    const std::array connected{controls.selector != TelePosition::neck,
                               controls.selector != TelePosition::bridge};
    const auto toneConductance = 1 / (wiring_.toneResistance * taper(controls.tone) + toneStep_);
    double busConductance = toneConductance;
    double busSource = toneConductance * toneVoltage_;
    for (std::size_t i = 0; i < coils_.size(); ++i) {
        if (connected[i]) {
            busConductance += coils_[i].conductance();
            busSource += coils_[i].source(emf[i]);
        }
    }

    const auto lowerResistance = wiring_.volumeResistance * taper(controls.volume);
    const auto upperResistance = wiring_.volumeResistance - lowerResistance;
    double bus, jack;
    if (lowerResistance == 0) {
        bus = busSource / (busConductance + 1 / upperResistance);
        jack = jackVoltage_ = 0;
    } else {
        const auto jackConductance = 1 / lowerResistance + 1 / wiring_.inputResistance + jackCapConductance_;
        const auto jackSource = jackCapConductance_ * jackVoltage_;
        const auto divider = 1 + upperResistance * jackConductance;
        bus = (busSource + jackSource / divider) / (busConductance + jackConductance / divider);
        jack = (bus + upperResistance * jackSource) / divider;
        jackVoltage_ = 2 * jack - jackVoltage_;
    }

    // An unselected winding still has its own capacitance and stored energy.
    // Its hot terminal floats independently of the selector bus.
    for (std::size_t i = 0; i < coils_.size(); ++i) {
        const auto midpoint = connected[i] ? bus : coils_[i].source(emf[i]) / coils_[i].conductance();
        coils_[i].advance(emf[i], midpoint);
    }
    toneVoltage_ += 2 * toneStep_ * toneConductance * (bus - toneVoltage_);
    return jackVoltage_;
}

}  // namespace vg
