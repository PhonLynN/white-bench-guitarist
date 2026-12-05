#include "vg/Articulation.hpp"
#include "vg/Hand.hpp"
#include "vg/String.hpp"
#include "vg/Performance.hpp"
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
    expect(std::abs(wound.outerRadius - .0005842) < 1.e-12 &&
           std::abs(wound.magneticAreaScale / round.magneticAreaScale - 3.24) < 1.e-12,
           "Mechanical radius must use the winding and magnetic sensitivity must use the core");
    expect(std::abs(wound.windingPitch - .0003556) < 1.e-12 && round.windingPitch == 0,
           "Only the close-wound string must have a winding pitch");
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

    const auto transient = [&](double magneticArea) {
        vg::StringSpec wire;
        wire.magneticAreaScale = magneticArea;
        vg::Guitar guitar(rate, 64, {{wire, {}, {}}});
        vg::MagneticPickupSource source(guitar, poles, rate);
        std::array tools{vg::Tool{vg::HandAnatomy::picking().pick, {-.0002, 0}}};
        const std::array goals{vg::ToolTarget{.536, {-.0002, 0}, {}}};
        for (int i = 0; i < 16; ++i) {
            guitar.step(tools, goals);
            output = source.step(guitar);
        }
        return output;
    };
    const auto unit = transient(1);
    expect(std::abs(unit) > 1.e-9 && std::abs(transient(2) - 2 * unit) < 1.e-12,
           "Equal string motion must induce voltage in proportion to the active magnetic area");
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

void checkMutedStrokeTiming() {
    for (const auto start : {.227, .913}) {
        for (const bool down : {true, false}) {
            const auto from = down ? -.004 : .021;
            const auto to = down ? .021 : -.004;
            const vg::rightHand::Stroke pick{.54, from, to, -.006, -.0002,
                                           {start, .040}, {start - .020, .018, .045, .016}};
            const std::array fingers{vg::leftHand::Contact{.211, .009, -.005, -.0022,
                {start - .061, .033}, vg::motion::Interval{start + .063, .020}}};
            std::array<vg::ToolTarget, 2> targets;
            vg::mutedStrum(start - .070, pick, fingers, targets);
            expect(targets[0].position.across == from && targets[1].position.down == -.005,
                   "An independent stroke must wait for its supplied time");
            vg::mutedStrum(start + .020, pick, fingers, targets);
            expect((down ? targets[0].velocity.across : -targets[0].velocity.across) > 0 &&
                   std::abs(targets[1].position.down + .0022) < 1.e-12,
                   "A single sweep must traverse the requested direction with the finger seated");
            vg::mutedStrum(start + .090, pick, fingers, targets);
            expect(targets[0].position.across == to && targets[1].position.down == -.005,
                   "The requested release must lift the finger");
        }
    }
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

void checkBeveledRelease() {
    constexpr vg::StringSpec spec;
    constexpr vg::ToolSpec pick{.00006, .000033, 13500, .22, {1.7e7, 13, .18},
                                0, .00065, 0, false, 26 * std::numbers::pi / 180};
    for (const auto rate : {96000., 192000.}) {
        vg::String string(spec, rate, 96);
        std::array tools{vg::Tool{pick, {-.00040, -.004}}};
        double peak = 0;
        for (int i = 0; i < rate * .014; ++i) {
            const double seconds = i / rate;
            const std::array target{vg::ToolTarget{.530, {-.00040, -.004 + seconds}, {0, 1}, -.35}};
            const auto result = string.step(tools, target);
            peak = std::max(peak, result.maximumContact);
            expect(result.contactConverged, "Beveled edge must converge through contact and release");
            expect(std::abs(result.midpointResidual) < 1.e-10, "Beveled edge must preserve contact work");
        }
        expect(peak > .05 && string.energy() > 1.e-8, "Beveled edge must transfer energy to the wire");
        expect(string.toolNormalLoad(0) == 0, "The wire must release from the beveled edge");
    }
}

void checkWindingContact() {
    constexpr double rate = 96000;
    constexpr vg::ToolSpec pick{.0002, .0002, 500, .37, {4.e6, 13, .18}, 0, .00016, 0, true};
    const auto winding = vg::WireConstruction{.0006604, .0003556}.make(.648, 146.832384);
    auto smooth = winding;
    smooth.windingPitch = 0;
    for (const auto spec : {smooth, winding}) {
        vg::String reference(spec, rate, 110), resolved(spec, rate, 110);
        std::array conventional{vg::Tool{pick, {-.0002 - spec.outerRadius, -.003}}};
        auto profiled = conventional;
        profiled[0].spec.resolveWindingSurface = true;
        double maximumDifference = 0;
        double maximumContact = 0;
        for (int i = 0; i < rate * .021; ++i) {
            const auto t = i / rate;
            const std::array target{vg::ToolTarget{.518 + .16 * t, {-.0002 - spec.outerRadius, -.003 + .47 * t},
                                                  {0, .47}, -.48, 0, .16}};
            const auto a = reference.step(conventional, target);
            const auto b = resolved.step(profiled, target);
            expect(a.contactConverged && b.contactConverged, "Winding contact must converge");
            maximumContact = std::max(maximumContact, b.maximumContact);
            maximumDifference = std::max(maximumDifference, std::abs(a.maximumContact - b.maximumContact));
        }
        expect(maximumContact > .02 && resolved.energy() > 1.e-8, "The pick must excite and release the string");
        expect(spec.windingPitch > 0 ? maximumDifference > 1.e-3 : maximumDifference == 0,
               "Only a wound string should change the contact reaction when resolving its winding");
    }
}

void checkLearnedStrum() {
    for (const double sign : {1., -1.}) {
        const vg::rightHand::Stroke geometry{.515, -.0045 * sign, .0455 * sign, -.005, -.0003,
                                            {.1, .065}, {.04, .03, .14, .03}};
        vg::performance::StrumIntent intent{0, .041 * sign, 4, .12, .052, .8, 217};
        const auto motion = vg::performance::planStrum(geometry, intent);
        const auto repeat = vg::performance::planStrum(geometry, intent);
        expect(motion && repeat && motion->sweepPath && repeat->sweepPath, "Need a learned strum path");
        const auto mid = (*motion->sweepPath)[2];
        expect(mid.elapsed == (*repeat->sweepPath)[2].elapsed, "A fixed seed must reproduce the performance");
        ++intent.seed;
        const auto variation = vg::performance::planStrum(geometry, intent);
        expect((*variation->sweepPath)[2].elapsed != mid.elapsed, "Changing the seed should vary the path");
        auto centered = intent;
        centered.variation = 0;
        const auto neutral = vg::performance::planStrum(geometry, centered);
        ++centered.seed;
        const auto differentSeed = vg::performance::planStrum(geometry, centered);
        for (std::size_t i = 0; i < neutral->sweepPath->size(); ++i) {
            const auto center = (*neutral->sweepPath)[i].elapsed;
            expect(center == (*differentSeed->sweepPath)[i].elapsed, "Zero variation must ignore the seed");
            for (const auto pass : {motion, variation})
                expect(std::abs((*pass->sweepPath)[i].elapsed - center) <= intent.maximumTimingDeviation + 1.e-10,
                       "The model must stay inside the user timing budget");
        }
        for (const auto pass : {motion, variation}) {
            const auto first = vg::rightHand::stroke(intent.firstTime, *pass);
            const auto last = vg::rightHand::stroke(intent.firstTime + intent.duration, *pass);
            expect(std::abs(first.position.across - intent.firstAcross) < 1.e-10 &&
                   std::abs(last.position.across - intent.lastAcross) < 1.e-10,
                   "Changing expression must preserve both timing anchors");
            for (const auto point : *pass->sweepPath) {
                const auto t = pass->sweep.start + point.elapsed;
                const auto at = vg::rightHand::stroke(t, *pass);
                const auto before = vg::rightHand::stroke(t - 1.e-7, *pass);
                expect(std::abs(at.position.across - point.across) < 1.e-10 &&
                       sign * at.velocity.across > 0 &&
                       std::abs(at.velocity.across - before.velocity.across) < .001,
                       "Each waypoint must be reached without a speed discontinuity");
            }
        }
        intent.lastAcross = 0;
        expect(!vg::performance::planStrum(geometry, intent), "A zero-width strum is invalid");
    }
}

void checkSweepGeometry() {
    const vg::rightHand::Stroke sweep{.515, -.005, .055, -.005, -.0003, {.10, .08},
                                     {.070, .020, .105, .024}, {}, {}, 0, 0, 0, 0, {}, .030};
    const auto middle = vg::rightHand::stroke(.14, sweep);
    const auto next = vg::rightHand::stroke(.140001, sweep);
    expect(std::abs(middle.x - .530) < 1.e-12 &&
           std::abs((next.x - middle.x) / .000001 - middle.axialVelocity) < 1.e-8,
           "The sweep must move the contact along the string with the corresponding velocity");

    auto shaped = sweep;
    shaped.checkpoint = vg::rightHand::SweepCheckpoint{.035, .005};
    for (const auto direction : {1., -1.}) {
        shaped.fromAcross = -.005 * direction;
        shaped.toAcross = .055 * direction;
        shaped.checkpoint->across = .005 * direction;
        const auto arrival = vg::rightHand::stroke(.135, shaped);
        const auto before = vg::rightHand::stroke(.135 - .000001, shaped);
        const auto after = vg::rightHand::stroke(.135 + .000001, shaped);
        expect(std::abs(arrival.position.across - shaped.checkpoint->across) < 1.e-12 &&
               std::abs(before.velocity.across - after.velocity.across) < .0003,
               "A sweep checkpoint must preserve lateral speed across the join");
        for (int i = 0; i <= 80; ++i) {
            const auto state = vg::rightHand::stroke(.10 + i * .001, shaped);
            expect(direction * state.velocity.across >= 0, "A shaped sweep must travel in one direction");
        }
    }

    const auto grazed = [](bool includeRadius) {
        vg::StringSpec spec;
        spec.outerRadius = .00030;
        vg::String string(spec, 96000, 64);
        vg::ToolSpec tip{.00020, .00020, 1100, .37, {4.e6, 13, .18}};
        tip.includeWireRadius = includeRadius;
        std::array tools{vg::Tool{tip, {-.00039, 0}}};
        std::array targets{vg::ToolTarget{.538, {-.00039, 0}, {}}};
        return string.step(tools, targets).maximumContact;
    };
    expect(grazed(false) == 0 && grazed(true) > .015,
           "A real pick can reach the wire surface while missing its centreline");
}

void checkHands() {
    constexpr double rate = 96000;
    constexpr vg::HandPoint tip{.324, -.00225, 0};
    for (const auto right : {false, true}) {
        for (std::size_t finger = 0; finger < vg::fingerCount; ++finger) {
            vg::Guitar guitar(rate, 40, {{vg::StringSpec{}, {}, {}}});
            vg::GuitarHands hands;
            const auto& hand = right ? hands.right() : hands.left();
            vg::HandInput input{};
            const auto& anatomy = hand.anatomy();
            input.pose.wrist = {tip.x - anatomy.fingers[finger].base.x, .010, -.052 * anatomy.forwardSign};
            input.fingers[finger] = {tip, {}, true};
            hands.step(guitar, right ? vg::HandInput{} : input, right ? input : vg::HandInput{});
            expect(hand.fingers()[finger].targetError < .00001, "A reachable fingertip goal must be achieved");
            expect(hands.normalLoad(guitar, 0, right, static_cast<vg::HandContact>(finger)) > .015,
                   "Each of the ten fingers must be able to load a string");
        }
    }

    vg::Hand command(vg::HandAnatomy::fretting());
    vg::HandInput pose{};
    pose.pose.wrist = {.348, .01, .060};
    pose.fingers[1] = {tip, {}, true};
    pose.fingers[2] = pose.fingers[1];
    const auto collision = command.step(pose, 1 / rate);
    expect(collision[1].x > 0 && collision[2].x < 0 && command.fingers()[2].interferes,
           "Overlapping fingers must not create two contacts at the same target");
    pose.pose.wrist.x += .030;
    pose.fingers[1].tip = vg::HandPoint{.7, 0, 0};
    pose.fingers[2] = {};
    command.step(pose, 1 / rate);
    expect(command.pose().wrist.x - .348 < .001 && command.fingers()[1].targetError > .20,
           "An impossible input must respect wrist speed and finger reach");

    vg::Hand pickHand(vg::HandAnatomy::picking());
    vg::HandInput grip{};
    grip.pose.wrist = {.50, -.01, -.040};
    grip.fingers[0].tip = vg::HandPoint{.480, .002, .008};
    grip.fingers[1].tip = vg::HandPoint{.484, .004, .011};
    grip.grip = vg::PickGrip{{.005, .005, .007}};
    expect(pickHand.step(grip, 1 / rate)[6].x > 0, "The opposed thumb and index must carry a pick");
    grip.fingers[0].tip = vg::HandPoint{.436, .003, -.005};
    expect(pickHand.step(grip, .25)[6].x < 0, "An open grip must release its pick contact");

    vg::Guitar guitar(rate, 40, {{vg::StringSpec{}, {0, -.025}, {}}, {vg::StringSpec{}, {0, .025}, {}}});
    vg::GuitarHands hands;
    vg::HandInput side{}, palm{};
    side.pose.wrist = {.310, -.00225, .048};
    side.fingers[1] = {{}, vg::FingerJoints{}, true, vg::FingerSurface::side};
    palm.pose.wrist = {.596, -.021, -.005};
    palm.palmContact = true;
    hands.step(guitar, side, palm);
    for (std::size_t s = 0; s < guitar.stringCount(); ++s)
        expect(hands.normalLoad(guitar, s, false, vg::HandContact::index) > .015,
               "The side of a straight finger must contact more than one string");
    expect(hands.normalLoad(guitar, 0, true, vg::HandContact::palm) > .015,
           "The palm must participate in the same string solve");

    vg::Hand braceHand(vg::HandAnatomy::fretting());
    vg::HandInput brace{};
    brace.pose.wrist = {.348, .010, .061};
    brace.fingers[0].tip = vg::HandPoint{.312, .022, .007};
    brace.thumbBrace = vg::ThumbBrace{.019, .18, .46, .026, .030, .0003};
    braceHand.step(brace, 1 / rate);
    expect(braceHand.fingers()[0].points.back().down >= .02219 && braceHand.braceLoad() > 0,
           "A planted thumb must respect the back of the neck and report its load");
}

void checkPhraseMotion() {
    using namespace vg::performance;
    const auto stroke = [](double time, double variation) {
        vg::rightHand::Stroke path{.49, .002, .059, -.006, .0002,
            {time - .012, .059}, {time - .024, .016, .053, .014}};
        return PhraseStrum{path, {.0105, .0525, 4, time, .041, variation, 412, .004}, .006};
    };
    const std::array events{stroke(.20, .85), stroke(.38, .85), stroke(.56, .85)};
    const PickPhrase first(events), repeat(events);
    double maxChange = 0.;
    for (int i = 0; i < 41; ++i) {
        const double dt = .001 * i;
        const auto a = first.at(.20 + dt);
        const auto b = first.at(.38 + dt);
        expect(a.position.across == repeat.at(.20 + dt).position.across,
               "A phrase with the same seed must replay exactly");
        maxChange = std::max(maxChange, std::abs(a.position.across - b.position.across));
    }
    expect(maxChange > .0001, "Repeated strokes may differ even with identical per-event intent and seed");
    for (const auto& event : events) {
        const auto& intent = event.intent;
        expect(std::abs(first.at(intent.firstTime).position.across - intent.firstAcross) < 1.e-10,
               "Variation must preserve the first string's time anchor");
        expect(first.at(intent.firstTime + intent.duration - event.maximumDurationDeviation).position.across
                      <= intent.lastAcross + 1.e-10 &&
               first.at(intent.firstTime + intent.duration + event.maximumDurationDeviation).position.across
                      >= intent.lastAcross - 1.e-10, "Phrase sweep duration must stay inside the user's range");
    }
    expect(first.at(.312).position.down == -.006, "A returning pick crosses the strings above the instrument");

    const auto cue = [](double earliest, double time, double x) {
        FrettingCue result{earliest, time, {x + .025, .017, .065}, {}};
        result.tips[1] = vg::HandPoint{x, -.0021, 0};
        return result;
    };
    const std::array cues{cue(.03, .11, .12), cue(.19, .20, .16), cue(.216, .222, .14)};
    const FrettingPhrase left(cues);
    const auto point = [&](double t) { return *left.at(t).fingers[1].tip; };
    expect(std::abs(point(.189).x - .12) < 1.e-11, "A fretting finger may not leave a held note before release");
    expect(point(.201).x > .12 && point(.201).x < .16 && point(.201).down < -.0021,
           "A late shift must still be in motion at the next onset");
    expect(left.at(.215).fingers[1].contact && std::abs(point(.2160001).x - point(.2159999).x) < .000001,
           "Retargeting preserves the fingertip state during a shift");
    expect(std::abs(point(.35).x - .14) < 1.e-11 && std::abs(point(.35).down + .0021) < 1.e-11,
           "A feasible target must settle at the requested fret");
}

void checkFingering() {
    using namespace vg::performance;
    constexpr std::array twoStrings{40, 45};
    // The later forced note needs the open A string, even though the earlier
    // A could normally be played open. The input need not be sorted by onset.
    const std::array notes{ScoreNote{.12, .36, 49, 1}, ScoreNote{.01, .28, 45}};
    const auto prepared = planFingering(notes, twoStrings);
    expect(prepared && (*prepared)[0] == StringPosition{1, 4} && (*prepared)[1] == StringPosition{0, 5},
           "A look-ahead choice must preserve the held note and obey the later forced string");
    expect(prepared == planFingering(notes, twoStrings), "The same score must give the same placements");

    const std::array collision{ScoreNote{.01, .28, 45, 1}, ScoreNote{.12, .36, 49, 1}};
    expect(!planFingering(collision, twoStrings),
           "The translator must report incompatible overlapping notes without truncating either");
    const std::array repeated{ScoreNote{.01, .12, 45, 1}, ScoreNote{.12, .36, 49, 1}};
    expect(planFingering(repeated, twoStrings).has_value(), "Release followed by onset can reuse the string");

    constexpr std::array tuning{40, 45, 50, 55, 59, 64};
    const auto chord = [&](std::array<int, 6> frets) {
        std::array<ScoreNote, 6> shape{};
        for (std::size_t s = 0; s < shape.size(); ++s) shape[s] = {.20, .40, tuning[s] + frets[s], s};
        return shape;
    };
    expect(planFingering(chord({1, 3, 3, 2, 1, 1}), tuning).has_value(),
           "A possible barre must leave a six-string F major available");
    expect(!planFingering(chord({1, 2, 0, 3, 4, 1}), tuning),
           "A barre cannot cover an intervening sounding open string");
    expect(!planFingering(chord({1, 2, 3, 4, 5, 12}), tuning),
           "A forced chord outside the selected hand span must be rejected");
    constexpr std::array sevenStrings{35, 40, 45, 50, 55, 59, 64};
    const std::array lowerBass{ScoreNote{0, .4, 35}};
    const auto extended = planFingering(lowerBass, sevenStrings);
    expect(extended && (*extended)[0] == StringPosition{0, 0}, "Tuning may include an extra bass string");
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
        checkMutedStrokeTiming();
        checkWireContact();
        checkRoundedEdge();
        checkBeveledRelease();
        checkWindingContact();
        checkLearnedStrum();
        checkSweepGeometry();
        checkHands();
        checkPhraseMotion();
        checkFingering();
        std::cout << "Full-string pitch, energy balance, fret contact, pick reaction and misses passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
