#pragma once

#include <array>

namespace vg {

enum class TelePosition { bridge, parallel, neck };

struct TeleCoil {
    double resistance;
    double inductance;
    double capacitance;
};

struct TeleWiring {
    // Player Telecaster service manual, 014-5212/5213: midpoint of each DCR range.
    // Inductance and winding capacitance are provisional parameters.
    TeleCoil bridge{10500, 3.35, 105.e-12};
    TeleCoil neck{8300, 2.55, 90.e-12};
    double volumeResistance = 250.e3;
    double toneResistance = 250.e3;
    double toneCapacitance = 50.e-9;
    double cableCapacitance = 470.e-12;
    double inputResistance = 1.e6;
};

struct TeleControls {
    TelePosition selector = TelePosition::bridge;
    double volume = 1;
    double tone = 1;
};

// Two wound voltage sources share the selector bus. The tone branch is on that
// bus, and the cable/amp load is at the jack, on the volume pot's wiper.
class TeleCircuit {
public:
    TeleCircuit(TeleWiring wiring, double sampleRate);
    double step(double bridgeEmf, double neckEmf, TeleControls controls);

private:
    struct CoilState {
        double inductorHistory;
        double seriesConductance;
        double capacitanceConductance;
        double current = 0;
        double voltage = 0;

        double source(double emf) const;
        double conductance() const;
        void advance(double emf, double midpointVoltage);
    };

    TeleWiring wiring_;
    double jackCapConductance_;
    double toneStep_;
    std::array<CoilState, 2> coils_;
    double jackVoltage_ = 0;
    double toneVoltage_ = 0;
};

}  // namespace vg
