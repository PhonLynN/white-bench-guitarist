#include "vg/String.hpp"
#include "vg/Pickup.hpp"
#include "vg/Telecaster.hpp"
#include "vg/Wire.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void checkFreeString(double rate) {
    vg::StringSpec spec;
    spec.lowDecay = spec.highDecay = 0;
    spec.axialRigidity = 0;
    vg::String string(spec, rate, 100);
    expect(std::abs(string.modalFrequency(1) - spec.openFrequency) < 1.e-12,
           "Open fundamental must match the physical tuning");
    expect(string.modalFrequency(9) > 9 * string.modalFrequency(1),
           "Bending stiffness must stretch high partials");
    string.exciteMode(1, {.001, -.0004});
    const auto initial = string.energy();
    for (int i = 0; i < rate / 2; ++i) {
        const auto result = string.step();
        expect(std::abs(result.stringEnergy - initial) < 1.e-12,
               "A lossless free string must retain its energy");
    }
}

void checkGeometricTension(double rate) {
    vg::StringSpec spec;
    spec.lowDecay = spec.highDecay = 0;
    const auto period = [&](double displacement) {
        vg::String string(spec, rate, 96);
        string.exciteMode(1, {displacement, 0});
        const auto initial = string.energy();
        int first = -1;
        double previous = displacement;
        for (int i = 0; i < rate / 12; ++i) {
            const auto step = string.step();
            expect(step.contactConverged, "The common tension iteration did not converge");
            expect(std::abs(step.stringEnergy - initial) < 2.e-10, "Elastic tension changed total energy");
            const auto current = string.displacement(.5 * spec.length).down;
            if (previous > 0 && current <= 0) {
                if (first >= 0) return (i - first) / rate;
                first = i;
            }
            previous = current;
        }
        throw std::runtime_error("Did not observe two mode crossings");
    };
    expect(period(.008) < period(.0005) * .99, "Large displacement must raise the string frequency");
}

void checkFretImpact(double rate, bool crowned = false) {
    vg::StringSpec spec;
    spec.lowDecay = spec.highDecay = 0;
    const vg::Fret fret{spec.length * .42, .00043, {8.e7, 30, .25},
                        crowned ? .0015 : 0., crowned ? .001 : 0.};
    vg::String string(spec, rate, 96, {fret});
    string.exciteMode(1, {-.0009, .00025});
    double maximum = 0;
    double maximumEnergy = 0;
    int impacts = 0;
    const auto initial = string.energy();
    for (int i = 0; i < rate / 4; ++i) {
        const auto step = string.step();
        maximum = std::max(maximum, step.maximumContact);
        maximumEnergy = std::max(maximumEnergy, step.stringEnergy);
        if (step.touchingFrets > 0) ++impacts;
        expect(step.contactConverged, "Single fret contact did not converge");
        expect(std::abs(step.midpointResidual) < 1.e-12, "Fret work failed the midpoint energy audit");
    }
    expect(impacts > 1 && maximum > .03, "Expected intermittent fret contact");
    expect(maximumEnergy <= initial + 1.e-11, "A fixed fret injected energy");
    expect(string.energy() < initial * .95, "Dissipative fret contact did not remove energy");
}

void checkWireConstruction() {
    const vg::WireConstruction solid{.000254, .000254};
    const auto round = solid.make(.648, 329.627557);
    const auto coreArea = std::numbers::pi * .000254 * .000254 / 4;
    expect(std::abs(round.linearDensity - 7850 * coreArea) < 1.e-12, "Plain wire density is wrong");
    const auto wound = vg::WireConstruction{.0011684, .0004572}.make(.648, 82.406889);
    const auto thick = vg::WireConstruction{.0011684, .0011684}.make(.648, 82.406889);
    expect(wound.linearDensity > round.linearDensity * 10 && wound.linearDensity < thick.linearDensity,
           "Close wound mass must include the helix with gaps");
    expect(wound.bendingRigidity < thick.bendingRigidity / 20,
           "The winding must not behave like a solid bar of the outer diameter");
    const vg::String tuned(wound, 96000, 128);
    expect(std::abs(tuned.modalFrequency(1) - 82.406889) < 1.e-10,
           "Wound string geometry changed the specified open tuning");
}

void checkPickup(double rate) {
    constexpr vg::CoilLoad spec;
    vg::PickupLoad dc(spec, rate);
    double output = 0;
    for (int i = 0; i < rate / 4; ++i) output = dc.step(1);
    const auto conductance = 1 / spec.inputResistance + 1 / spec.volumeResistance;
    expect(std::abs(output - 1 / (1 + spec.coilResistance * conductance)) < 1.e-9,
           "The pickup load did not match its DC divider");
    for (const auto frequency : {350., 3200., 7800.}) {
        vg::PickupLoad response(spec, rate);
        using Complex = std::complex<double>;
        constexpr Complex imaginary(0, 1);
        const auto omega = 2 * std::numbers::pi * frequency / rate;
        const auto s = imaginary * 2. * rate * std::tan(.5 * omega);
        const auto admittance = conductance + s * (spec.windingCapacitance + spec.cableCapacitance)
                              + s * spec.toneCapacitance / (1. + s * spec.toneCapacitance * spec.toneResistance);
        const auto expected = 1. / (1. + (spec.coilResistance + s * spec.inductance) * admittance);
        double inputEnergy = 0;
        double outputEnergy = 0;
        for (int i = 0; i < rate / 5; ++i) {
            const auto target = std::sin((i + 1) * omega);
            const auto sample = response.step(.5 * (target + std::sin(i * omega)));
            if (i >= rate / 10) {
                inputEnergy += target * target;
                outputEnergy += sample * sample;
            }
        }
        expect(std::abs(std::sqrt(outputEnergy / inputEnergy) - std::abs(expected)) < .001,
               "AC load differs from the analog network after bilinear mapping");
    }
    constexpr vg::PickupPole pole{.601, .0025, 0, .0034, .0023};
    const auto centre = vg::MagneticPickupSource::flux(pole, {});
    const auto up = vg::MagneticPickupSource::flux(pole, {-.0003, 0});
    const auto down = vg::MagneticPickupSource::flux(pole, {.0003, 0});
    expect(up > centre && down < centre && centre - down > up - centre,
           "A string nearer the pole must have a stronger, nonlinear response");
    expect(vg::MagneticPickupSource::flux(pole, {0, -.0002}) == vg::MagneticPickupSource::flux(pole, {0, .0002}),
           "A centred pole must be symmetric across the string");
    vg::Guitar quiet(rate, 64, {{{}, {}, {}}});
    const std::array poles{pole};
    vg::MagneticPickup pickup(quiet, poles, spec, rate);
    for (int i = 0; i < 8; ++i) expect(pickup.step(quiet) == 0, "A still string cannot induce a voltage");
}

void checkTelecaster(double rate) {
    constexpr vg::TeleWiring wiring;
    using Complex = std::complex<double>;
    constexpr Complex imaginary{0, 1};
    constexpr std::array settings{
        vg::TeleControls{vg::TelePosition::bridge, 1, 1},
        vg::TeleControls{vg::TelePosition::parallel, 1, 1},
        vg::TeleControls{vg::TelePosition::neck, 1, 1},
        vg::TeleControls{vg::TelePosition::bridge, .5, 1},
        vg::TeleControls{vg::TelePosition::bridge, 1, .2},
    };
    for (const auto controls : settings) {
        for (const auto frequency : {350., 3200., 7800.}) {
            vg::TeleCircuit circuit(wiring, rate);
            const auto omega = 2 * std::numbers::pi * frequency / rate;
            const auto s = 2. * rate * std::tan(.5 * omega) * imaginary;
            const auto lower = wiring.volumeResistance * std::pow(controls.volume, 3.321928094887362);
            const auto upper = wiring.volumeResistance - lower;
            const auto jackY = 1 / lower + 1 / wiring.inputResistance + s * wiring.cableCapacitance;
            const auto toneR = wiring.toneResistance * std::pow(controls.tone, 3.321928094887362);
            const auto toneY = 1. / (toneR + 1. / (s * wiring.toneCapacitance));
            const auto divider = 1. + upper * jackY;
            auto busY = toneY + jackY / divider;
            Complex source;
            const auto connect = [&](vg::TeleCoil coil, Complex voltage) {
                const auto z = coil.resistance + s * coil.inductance;
                busY += 1. / z + s * coil.capacitance;
                source += voltage / z;
            };
            if (controls.selector != vg::TelePosition::neck) connect(wiring.bridge, 1.);
            if (controls.selector != vg::TelePosition::bridge) connect(wiring.neck, .6 * imaginary);
            const auto expected = std::abs(source / (busY * divider));
            const int count = static_cast<int>(rate / 5);
            Complex measured;
            for (int i = 0; i < count; ++i) {
                const auto before = i * omega;
                const auto after = (i + 1) * omega;
                const auto b = .5 * (std::cos(before) + std::cos(after));
                const auto n = -.3 * (std::sin(before) + std::sin(after));
                const auto out = circuit.step(b, n, controls);
                if (i >= count / 2) measured += out * std::exp(-imaginary * after);
            }
            expect(std::abs(2 * std::abs(measured) / (count - count / 2) - expected) < .001,
                   "Telecaster network differs from its independent complex-impedance solution");
            expect(circuit.step(1, 1, {controls.selector, 0, 1}) == 0,
                   "Volume zero must take the jack tip to ground");
        }
    }
    vg::TeleCircuit isolated(wiring, rate);
    for (int i = 0; i < rate / 30; ++i) {
        const auto unselected = std::sin(i * .16);
        expect(isolated.step(0, unselected, {vg::TelePosition::bridge, 1, 1}) == 0,
               "An unselected neck coil leaked into the bridge position");
    }
}

void checkPickReaction(double rate) {
    vg::StringSpec spec;
    constexpr vg::ToolSpec pick{.00044, .0002, 1100, .37, {4.e6, 13, .18}};
    for (const auto height : {-.00023, -.001}) {
        vg::String string(spec, rate, 110);
        const vg::Vec2 start{height, -.0023};
        std::array tools{vg::Tool{pick, start}};
        std::array freeTools{vg::Tool{pick, start}};
        vg::String free(spec, rate, 110);
        const auto collides = height > -.0005;
        double peakReaction = 0, deflection = 0;
        for (int i = 0; i < rate / 12; ++i) {
            const auto time = i / rate;
            const auto phase = std::clamp(time / .010, 0.0, 1.0);
            const auto sweep = -.0023 + .0046 * phase * phase * (3 - 2 * phase);
            const auto velocity = .0046 * 6 * phase * (1 - phase) / .010;
            const std::array target{vg::ToolTarget{.537, {height, sweep}, {0, velocity}}};
            const std::array freeTarget{vg::ToolTarget{.537, {-.001, sweep}, {0, velocity}}};
            const auto state = string.step(tools, target);
            free.step(freeTools, freeTarget);
            peakReaction = std::max(peakReaction, std::hypot(tools[0].stringReaction.down,
                                                             tools[0].stringReaction.across));
            deflection = std::max(deflection, std::abs(tools[0].position.across - freeTools[0].position.across));
            expect(state.contactConverged, "Pick contact did not converge");
            expect(std::abs(state.midpointResidual) < 1.e-12, "Pick work failed the energy audit");
        }
        if (collides) {
            expect(peakReaction > .04 && deflection > 1.e-5, "String must push back on the pick");
            expect(string.energy() > 1.e-6, "A crossing pick did not excite the string");
        } else {
            expect(peakReaction == 0 && string.energy() == 0, "A missed string must receive zero energy");
        }
        expect(tools[0].stringReaction.dot(tools[0].stringReaction) == 0, "Pick did not separate");
    }
}

void checkSharedPick() {
    constexpr double rate = 96000;
    constexpr vg::StringSpec spec;
    constexpr vg::ToolSpec pick{.00044, .0002, 1100, .37, {4.e6, 13, .18}};
    vg::Guitar guitar(rate, 96, {{spec, {0, 0}, {}}, {spec, {0, .012}, {}}, {spec, {0, .024}, {}}});
    std::array tools{vg::Tool{pick, {-.00023, -.0015}}};
    std::array<int, 3> first{-1, -1, -1};
    for (int i = 0; i < 4000; ++i) {
        const auto seconds = i / rate;
        const auto across = -.0015 + .45 * seconds;
        const auto down = seconds < .034 ? -.00023 : -.00023 - .3 * (seconds - .034);
        const std::array target{vg::ToolTarget{.537, {down, across}, {seconds < .034 ? 0.0 : -.3, .45}}};
        const auto states = guitar.step(tools, target);
        for (std::size_t j = 0; j < states.size(); ++j) {
            expect(states[j].contactConverged, "Shared contact solve did not converge");
            if (first[j] < 0 && states[j].maximumContact > .03) first[j] = i;
        }
    }
    expect(first[0] >= 0 && first[1] > first[0] && first[2] == -1, "Expected two crossings and a missed string");
    expect(guitar.string(2).energy() == 0, "The uncontacted string received excitation");
}

void checkWireContact() {
    constexpr double rate = 96000;
    constexpr vg::StringSpec spec;
    constexpr vg::ToolSpec tip{.00068, .0004, 3200, .8, {4.e6, 13, .18}};
    vg::Guitar guitar(rate, 64, {{spec, {}, {}, .0004}, {spec, {0, .0015}, {}, .0004}});
    std::array tools{vg::Tool{tip, {0, -.0013}}};
    double peakLoad = 0;
    double neighborEnergy = 0;
    for (int sample = 0; sample < .035 * rate; ++sample) {
        const auto time = sample / rate;
        const auto phase = std::clamp(time / .012, 0., 1.);
        const auto walk = -.0013 + .0017 * phase * phase * (3 - 2 * phase);
        const auto speed = .0017 * 6 * phase * (1 - phase) / .012;
        const std::array target{vg::ToolTarget{spec.length * .5, {0, walk}, {0, speed}}};
        const auto states = guitar.step(tools, target);
        peakLoad = std::max(peakLoad, guitar.wireContactLoad(0, 1));
        neighborEnergy = std::max(neighborEnergy, states[1].stringEnergy);
        expect(guitar.string(1).toolNormalLoad(0) == 0, "The tool must never touch the second string");
        for (const auto& state : states) {
            expect(state.contactConverged, "Wire contact did not converge");
            expect(std::abs(state.midpointResidual) < 1.e-10, "Wire contact work failed the energy audit");
        }
    }
    expect(peakLoad > .01 && neighborEnergy > 1.e-8, "Contact did not transfer motion to the second string");
}

void checkFretting(double rate) {
    constexpr vg::StringSpec spec;
    constexpr vg::ToolSpec finger{.0032, .0035, 1250, 3.6, {1.2e6, 125, .65}};
    auto frets = vg::String::frets(spec.length, 22, .00035, .0034, .00007, {5.e8, 24, .22});
    const auto x = frets[4].x - .0065;
    vg::String string(spec, rate, 192, std::move(frets));
    std::array tools{vg::Tool{finger, {-.0050, 0}}};
    int seated = 0;
    for (int i = 0; i < rate * .23; ++i) {
        const auto seconds = i / rate;
        const auto phase = std::clamp(seconds / .073, 0.0, 1.0);
        const auto height = -.0050 + .0045 * phase * phase * (3 - 2 * phase);
        const auto speed = .0045 * 6 * phase * (1 - phase) / .073;
        const std::array target{vg::ToolTarget{x, {height, 0}, {speed, 0}}};
        const auto state = string.step(tools, target);
        expect(state.contactConverged, "Finger and fret solve did not converge");
        if (seconds >= .18 && state.supportingFret == 5) ++seated;
    }
    expect(seated >= .049 * rate, "A fingertip behind fret five did not form a stable speaking segment");
    expect(std::abs(string.modalFrequency(1) - spec.openFrequency) < 1.e-12,
           "Fretting changed the unloaded mode frequencies");
}

void checkRoundedEdge() {
    constexpr double rate = 96000;
    constexpr vg::StringSpec spec;
    constexpr vg::ToolSpec bevel{.00024, .00024, 1300, .55, {1.1e6, 4.5, .23}, 0, .00023};
    for (const auto angle : {0.0, .5 * std::numbers::pi}) {
        vg::String string(spec, rate, 96);
        std::array tools{vg::Tool{bevel, {-.00038, -.0012}}};
        double peak = 0;
        for (int i = 0; i < rate * .031; ++i) {
            const auto phase = std::clamp(i / (rate * .012), 0.0, 1.0);
            const auto across = -.0012 + .0024 * phase * phase * (3 - 2 * phase);
            const auto speed = .0024 * 6 * phase * (1 - phase) / .012;
            const std::array target{vg::ToolTarget{.539, {-.00038, across}, {0, speed}, angle}};
            const auto result = string.step(tools, target);
            expect(result.contactConverged, "Oriented edge contact did not converge");
            peak = std::max(peak, result.maximumContact);
        }
        if (angle == 0) expect(peak > .01, "The raised end of the pick edge should reach the string");
        else expect(peak == 0, "The same trajectory with a flat edge should miss");
    }
}

}  // namespace

int main() {
    try {
        for (const auto rate : {96000.0, 192000.0}) {
            checkFreeString(rate);
            checkGeometricTension(rate);
            checkFretImpact(rate);
            checkFretImpact(rate, true);
            checkPickReaction(rate);
            checkFretting(rate);
            checkPickup(rate);
            checkTelecaster(rate);
        }
        checkWireConstruction();
        checkSharedPick();
        checkWireContact();
        checkRoundedEdge();
        std::cout << "Full-string pitch, energy balance, fret contact, pick reaction and misses passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
