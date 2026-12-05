#include "vg/Articulation.hpp"
#include "vg/String.hpp"
#include "vg/Pickup.hpp"
#include "vg/Performance.hpp"
#include "vg/Telecaster.hpp"
#include "vg/Wire.hpp"
#include "HandLab.hpp"
#include "Strum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr vg::ContactMaterial steelFret{5.e8, 24, .22};
constexpr vg::ToolSpec pick{.00044, .00020, 1100, .37, {4.e6, 13, .18}};
constexpr vg::ToolSpec finger{.0032, .0035, 1250, 3.6, {1.2e6, 125, .65}};
constexpr vg::StringSpec wire;
constexpr double leftHome = -.0050;

using vg::motion::move;
using vg::motion::pulse;
using vg::motion::Ramp;

vg::ToolTarget openSweep(double time, double start, double tilt, double backswing = 0) {
    constexpr double home = -.0032;
    constexpr double depth = -.00021;
    constexpr double low = -.0045;
    constexpr double high = .057;
    const auto swingStart = start - (backswing > 0 ? .015 : 0);
    const auto swingDuration = backswing > 0 ? .078 : .080;
    return vg::rightHand::stroke(time, {.537, low, high, home, depth, {swingStart, swingDuration},
        {swingStart - .040, .025, swingDuration + .017, .035}, .010, {}, 0, 0, tilt,
        backswing, {start - .090, .042}});
}

enum class Gesture { miss, graze, open, fretted, dead, buzz, press };

enum class GuitarRevision { reference, pickup, wires, instrument };

struct Scenario {
    std::string_view name;
    Gesture gesture;
};

constexpr std::array scenarios{
    Scenario{"01-miss", Gesture::miss}, Scenario{"02-graze", Gesture::graze},
    Scenario{"03-open", Gesture::open}, Scenario{"04-fret-5", Gesture::fretted},
    Scenario{"05-muted-pluck", Gesture::dead}, Scenario{"06-low-action", Gesture::buzz},
    Scenario{"07-left-hand-press", Gesture::press}};

class PickupCircuit {
public:
    explicit PickupCircuit(double rate) {
        constexpr double resistance = 6200;
        constexpr double inductance = 2.4;
        constexpr double load = 200000;
        constexpr double cable = 570.e-12;
        const auto dc = resistance + load;
        const auto linear = 2 * rate * (inductance + resistance * load * cable);
        const auto quadratic = 4 * rate * rate * inductance * load * cable;
        const auto denominator = dc + linear + quadratic;
        feed_ = load / denominator;
        first_ = 2 * (dc - quadratic) / denominator;
        second_ = (dc - linear + quadratic) / denominator;
    }

    double tick(double inducedVoltage) {
        const auto out = feed_ * inducedVoltage + state1_;
        state1_ = 2 * feed_ * inducedVoltage - first_ * out + state2_;
        state2_ = feed_ * inducedVoltage - second_ * out;
        return out;
    }

private:
    double feed_, first_, second_, state1_ = 0, state2_ = 0;
};

void modelFretCrowns(std::vector<vg::Fret>& frets) {
    for (auto& fret : frets) {
        fret.crownRadius = .0015;
        fret.crownHalfWidth = .0010;
    }
}

void writeWave(const std::filesystem::path& file, const std::vector<float>& signal, std::uint32_t rate) {
    std::ofstream stream(file, std::ios::binary);
    const auto integer = [&](std::uint32_t value, int width) {
        for (int byte = 0; byte < width; ++byte) stream.put(static_cast<char>(value >> (8 * byte)));
    };
    const auto bytes = static_cast<std::uint32_t>(signal.size() * sizeof(float));
    stream.write("RIFF", 4);
    integer(36 + bytes, 4);
    stream.write("WAVEfmt ", 8);
    integer(16, 4);
    integer(3, 2);
    integer(1, 2);
    integer(rate, 4);
    integer(rate * sizeof(float), 4);
    integer(sizeof(float), 2);
    integer(32, 2);
    stream.write("data", 4);
    integer(bytes, 4);
    stream.write(reinterpret_cast<const char*>(signal.data()), bytes);
    if (!stream) throw std::runtime_error("Cannot write audio output");
}

struct TeleDemoSetting {
    std::string_view file;
    vg::TeleControls controls;
    double cableCapacitance = 470.e-12;
};

constexpr std::array teleDemo{
    TeleDemoSetting{"01-bridge", {vg::TelePosition::bridge, 1, 1}},
    TeleDemoSetting{"02-parallel", {vg::TelePosition::parallel, 1, 1}},
    TeleDemoSetting{"03-neck", {vg::TelePosition::neck, 1, 1}},
    TeleDemoSetting{"04-bridge-tone-2", {vg::TelePosition::bridge, 1, .2}},
    TeleDemoSetting{"05-bridge-volume-5", {vg::TelePosition::bridge, .5, 1}},
    TeleDemoSetting{"06-bridge-higher-cable-capacitance", {vg::TelePosition::bridge, 1, 1}, 940.e-12},
};

std::array<vg::PickupPole, 6> telePoles(bool bridge) {
    constexpr std::array bridgeGaps{.00286, .00270, .00255, .00262, .00245, .00235};
    constexpr std::array neckGaps{.00315, .00300, .00287, .00295, .00278, .00265};
    std::array<vg::PickupPole, 6> poles{};
    for (std::size_t i = 0; i < poles.size(); ++i) {
        const auto tipDistance = bridge ? .043 - .0022 * static_cast<double>(i) : .155;
        poles[i] = {wire.length - tipDistance, bridge ? bridgeGaps[i] : neckGaps[i], 0,
                    bridge ? .0033 : .0040, bridge ? .0024 : .0022, 1};
    }
    return poles;
}

class TeleDemo {
public:
    TeleDemo(const vg::Guitar& guitar, int rate, int count, bool captureStringEmf = false)
        : bridge_(guitar, telePoles(true), rate), neck_(guitar, telePoles(false), rate),
          captureStringEmf_(captureStringEmf) {
        circuits_.reserve(teleDemo.size());
        for (std::size_t i = 0; i < teleDemo.size(); ++i) {
            vg::TeleWiring wiring;
            wiring.cableCapacitance = teleDemo[i].cableCapacitance;
            circuits_.emplace_back(wiring, rate);
            signals_[i].reserve(count);
        }
        if (captureStringEmf_)
            for (auto& pickup : stringEmf_) for (auto& string : pickup) string.reserve(count);
    }

    void step(const vg::Guitar& guitar, bool record = true) {
        std::array<std::array<double, 6>, 2> contributions{};
        const auto bridge = bridge_.step(guitar, captureStringEmf_ ? std::span<double>(contributions[0]) : std::span<double>{});
        const auto neck = neck_.step(guitar, captureStringEmf_ ? std::span<double>(contributions[1]) : std::span<double>{});
        for (std::size_t i = 0; i < teleDemo.size(); ++i) {
            const auto out = circuits_[i].step(bridge, neck, teleDemo[i].controls);
            if (record) signals_[i].push_back(static_cast<float>(out));
        }
        if (record && captureStringEmf_)
            for (std::size_t pickup = 0; pickup < contributions.size(); ++pickup)
                for (std::size_t string = 0; string < contributions[pickup].size(); ++string)
                    stringEmf_[pickup][string].push_back(static_cast<float>(contributions[pickup][string]));
    }

    void write(const std::filesystem::path& folder, int rate) const {
        for (std::size_t i = 0; i < teleDemo.size(); ++i)
            writeWave(folder / (std::string(teleDemo[i].file) + ".wav"), signals_[i], rate);
        if (captureStringEmf_) {
            constexpr std::array labels{"bridge", "neck"};
            for (std::size_t pickup = 0; pickup < labels.size(); ++pickup)
                for (std::size_t string = 0; string < stringEmf_[pickup].size(); ++string)
                    writeWave(folder / (std::string(labels[pickup]) + "-emf-" + std::to_string(6 - string) + ".wav"),
                              stringEmf_[pickup][string], rate);
        }
    }

private:
    vg::MagneticPickupSource bridge_, neck_;
    std::vector<vg::TeleCircuit> circuits_;
    std::array<std::vector<float>, teleDemo.size()> signals_;
    bool captureStringEmf_;
    std::array<std::array<std::vector<float>, 6>, 2> stringEmf_;
};

void simulate(const std::filesystem::path& folder, Scenario scenario, int rate, std::size_t modes,
              bool crownedFrets = false) {
    const bool lowAction = scenario.gesture == Gesture::buzz;
    auto frets = vg::String::frets(wire.length, 22, lowAction ? .00002 : .00035,
                                        lowAction ? .00025 : .0034, lowAction ? 0 : .00007, steelFret);
    if (crownedFrets) modelFretCrowns(frets);
    vg::String string(wire, rate, modes, frets);
    PickupCircuit pickup(rate);
    const auto fretting = scenario.gesture == Gesture::fretted || scenario.gesture == Gesture::press;
    const auto muted = scenario.gesture == Gesture::dead;
    const auto leftX = muted ? frets[5].x - .014 : frets[4].x - .0065;
    auto pickHeight = -.00023;
    if (scenario.gesture == Gesture::miss || scenario.gesture == Gesture::press) pickHeight = -.0010;
    if (scenario.gesture == Gesture::graze) pickHeight = -.000425;
    if (lowAction) pickHeight = -.00010;
    std::array tools{vg::Tool{finger, {leftHome, 0}}, vg::Tool{pick, {pickHeight, -.0023}}};
    std::array<vg::ToolTarget,2> targets{};
    const auto sampleCount = rate * 4 / 5;
    std::vector<float> signal;
    signal.reserve(sampleCount);
    const auto base = folder / scenario.name;
    std::ofstream trace(base.string() + ".csv");
    trace << "time_s,pick_force_N,finger_force_N,loaded_fret,loaded_frets,bridge_force_N,"
             "string_energy_J,balance_residual_J,pick_across_m,pick_down_m,converged\n";
    double maximumResidual = 0, maximumPick = 0, maximumFinger = 0, maximumOutput = 0;
    int lastFret = -1, settledFret = -1, settledFretSamples = 0, unconverged = 0, fretSamples = 0;
    const auto hasLeftContact = fretting || muted;
    const auto downEnd = muted ? -.00308 : -.0005;
    for (int i = 0; i < sampleCount; ++i) {
        const double time = static_cast<double>(i) / rate;
        const auto sweep = move(time, .200, .010, -.0023, .0023);
        const auto down = move(time, .041, scenario.gesture == Gesture::press ? .012 : .073,
                               leftHome, hasLeftContact ? downEnd : leftHome);
        if (scenario.gesture == Gesture::fretted && i == rate * 185 / 1000)
            pickHeight = string.displacement(.537).down - .00023;
        targets[0] = {leftX, {down.value, 0}, {down.velocity, 0}};
        targets[1] = {.537, {pickHeight, sweep.value}, {0, sweep.velocity}};
        const auto state = string.step(tools, targets);
        const auto sensed = string.averageVelocity(wire.length - .047, .008);
        const auto rawVoltage = sensed.down * .060 + sensed.across * .013;
        const auto audio = pickup.tick(rawVoltage);
        signal.push_back(static_cast<float>(audio));
        const auto pickForce = std::hypot(tools[1].stringReaction.down, tools[1].stringReaction.across);
        const auto fingerForce = std::hypot(tools[0].stringReaction.down, tools[0].stringReaction.across);
        maximumPick = std::max(maximumPick, pickForce);
        maximumFinger = std::max(maximumFinger, fingerForce);
        maximumOutput = std::max(maximumOutput, std::abs(audio));
        maximumResidual = std::max(maximumResidual, std::abs(state.midpointResidual));
        if (!state.contactConverged) ++unconverged;
        if (state.supportingFret >= 0) ++fretSamples;
        if (time > .16 && time < .19 && state.supportingFret == 5) ++settledFretSamples;
        if (time > .16 && time < .19) settledFret = state.supportingFret;
        if (state.supportingFret >= 0) lastFret = state.supportingFret;
        if (i % (rate / 6000) == 0) {
            trace << time << ',' << pickForce << ',' << fingerForce << ',' << state.supportingFret << ','
                  << state.touchingFrets << ',' << state.bridgeForce << ',' << state.stringEnergy << ','
                  << state.midpointResidual << ',' << tools[1].position.across << ','
                  << tools[1].position.down << ',' << state.contactConverged << '\n';
        }
    }
    writeWave(base.string() + ".wav", signal, static_cast<std::uint32_t>(rate));
    std::cout << scenario.name << " pick=" << maximumPick << " N, finger=" << maximumFinger
              << " N, peak DI=" << maximumOutput << ", fretted samples=" << fretSamples
              << ", pre-pick fret=" << settledFret << ", pre-pick fret-5 frames=" << settledFretSamples
              << ", last fret=" << lastFret << ", string energy residual=" << maximumResidual
              << " J, unconverged=" << unconverged << '\n';
}

enum class Sweep { full, partial, muted, even };

constexpr double spacing = .0105;

std::vector<vg::StringSetup> sixStrings(bool fretboard, GuitarRevision revision = GuitarRevision::reference) {
    constexpr std::array tuning{82.406889, 110., 146.832384, 195.997718, 246.941651, 329.627557};
    constexpr std::array density{.0062, .0035, .00205, .00102, .00053, .00028};
    constexpr std::array rigidity{.00048, .00019, .000076, .000048, .000014, .000004};
    constexpr std::array axial{39000., 31000., 19000., 16200., 10500., 5500.};
    constexpr std::array outside{46., 36., 26., 17., 13., 10.};
    constexpr std::array cores{18., 16., 14., 17., 13., 10.};
    constexpr double mil = .0000254;
    std::vector<vg::StringSetup> layout;
    for (std::size_t i = 0; i < tuning.size(); ++i) {
        auto spec = wire;
        spec.openFrequency = tuning[i];
        spec.linearDensity = density[i];
        spec.bendingRigidity = rigidity[i];
        spec.axialRigidity = axial[i];
        if (revision == GuitarRevision::wires || revision == GuitarRevision::instrument)
            spec = vg::WireConstruction{outside[i] * mil, cores[i] * mil}.make(wire.length, tuning[i]);
        auto frets = fretboard ? vg::String::frets(spec.length, 22, .00035, .0034, .00007, steelFret)
                               : std::vector<vg::Fret>{};
        if (revision == GuitarRevision::instrument) modelFretCrowns(frets);
        layout.push_back({spec, {0, i * spacing}, std::move(frets)});
    }
    return layout;
}

void strum(const std::filesystem::path& folder, int rate, std::size_t modes, Sweep sweep,
           std::string_view study = {}, double tilt = 0) {
    vg::Guitar guitar(rate, modes, sixStrings(false));
    constexpr std::size_t strings = 6;
    std::vector<PickupCircuit> pickups(strings, PickupCircuit(rate));
    std::vector tools{vg::Tool{pick, sweep == Sweep::even ? openSweep(0, .075, tilt).position
                                                         : vg::Vec2{-.00021, -.003}}};
    const auto center = 2.5 * spacing;
    if (sweep == Sweep::muted) {
        auto flatFinger = finger;
        flatFinger.acrossHalfLength = center + .001;
        tools.push_back({flatFinger, {leftHome, center}});
    }
    std::array<double, strings> firstHit;
    firstHit.fill(-1);
    std::array<double, strings> maximum{};
    std::array<double, strings> attackEnergy{};
    std::array<int, strings> attackSamples{};
    std::vector<float> signal;
    signal.reserve(rate / 2);
    for (int i = 0; i < rate / 2; ++i) {
        const double time = static_cast<double>(i) / rate;
        const auto across = move(time, .045, .087, -.003, .057);
        const auto lift = move(time, .094, .006, -.00021, sweep == Sweep::partial ? -.0014 : -.00021);
        const std::array targets{
            sweep == Sweep::even ? openSweep(time, .075, tilt)
                                 : vg::ToolTarget{.537, {lift.value, across.value}, {lift.velocity, across.velocity}},
            vg::leftHand::contact(time, {.198, center, leftHome, -.00258, {0, .027}})};
        guitar.step(tools, std::span(targets).first(tools.size()));
        double sample = 0;
        for (std::size_t string = 0; string < strings; ++string) {
            const auto sensed = guitar.string(string).averageVelocity(wire.length - .047, .008);
            const auto voltage = pickups[string].tick(sensed.down * .060 + sensed.across * .013);
            sample += voltage;
            const auto force = guitar.string(string).toolNormalLoad(0);
            maximum[string] = std::max(maximum[string], force);
            if (firstHit[string] < 0 && force > .003) firstHit[string] = time;
            if (firstHit[string] >= 0 && time < firstHit[string] + .050) {
                attackEnergy[string] += voltage * voltage;
                ++attackSamples[string];
            }
        }
        signal.push_back(static_cast<float>(sample));
    }
    const auto name = sweep == Sweep::even ? study : sweep == Sweep::partial ? "09-shared-pick-partial" :
                      sweep == Sweep::muted ? "10-shared-pick-muted" : "08-shared-pick-full";
    writeWave(folder / (std::string(name) + ".wav"), signal, static_cast<std::uint32_t>(rate));
    std::ofstream trace(folder / (std::string(name) + ".csv"));
    trace << "string,first_contact_s,peak_N,di_attack_rms\n";
    std::cout << name << " first contacts:";
    for (std::size_t i = 0; i < strings; ++i) {
        const auto attack = std::sqrt(attackEnergy[i] / std::max(1, attackSamples[i]));
        trace << strings - i << ',' << firstHit[i] << ',' << maximum[i] << ',' << attack << '\n';
        std::cout << ' ' << firstHit[i];
    }
    std::cout << '\n';
}

constexpr double funkSubdivision = 60.0 / (108 * 4);
constexpr double funkLead = .105;
constexpr double sweepMargin = .0045;
constexpr double indexX = .648 * (1 - .6674199271) - .0065;

enum class PadProfile { point, wide, yielding };

struct FunkCase {
    std::string_view name;
    std::string_view strokes;
    int dampingFingers;
    PadProfile pad = PadProfile::point;
    int firstString = 2;
    int lastString = 4;
    double strokeSpacing = funkSubdivision;
    double openTail = .84;
    bool evenOpen = false;
    double openTilt = 0;
    double firstStrokeInterval = 0;
    double downBackswing = 0;
    GuitarRevision revision = GuitarRevision::reference;
    bool telecaster = false;
};

vg::ToolSpec mutePad(PadProfile profile, double span, bool leading) {
    auto flat = finger;
    flat.acrossHalfLength = span;
    flat.gripStiffness = leading ? 4900 : 2200;
    flat.gripDamping = 5.0;
    if (profile == PadProfile::wide) {
        flat.axialHalfLength = leading ? .010 : .012;
        flat.material = {9.e5, 350, .65, 1.2, true};
    } else if (profile == PadProfile::yielding) {
        flat.axialHalfLength = leading ? .012 : .015;
        flat.material = {3.2e5, 155, .72, .77, true};
    }
    return flat;
}

void funk(const std::filesystem::path& folder, int rate, std::size_t modes, FunkCase example) {
    constexpr std::size_t strings = 6;
    vg::Guitar guitar(rate, modes, sixStrings(true, example.revision));
    std::vector<PickupCircuit> pickups(strings, PickupCircuit(rate));
    std::optional<vg::MagneticPickup> magneticPickup;
    if (!example.telecaster &&
        (example.revision == GuitarRevision::pickup || example.revision == GuitarRevision::instrument)) {
        constexpr std::array gaps{.00285, .00272, .00260, .00264, .00249, .00240};
        constexpr std::array offsets{.00015, .00004, -.00004, .00005, .00008, -.00012};
        std::array<vg::PickupPole, strings> poles{};
        for (std::size_t i = 0; i < strings; ++i)
            poles[i] = {wire.length - .047 + .0015 * (static_cast<double>(i) - 2.5),
                        gaps[i], offsets[i], .0034, .0023, 1};
        magneticPickup.emplace(guitar, poles, vg::CoilLoad{}, rate);
    }
    const vg::ToolSpec bevel{.00024, .00024, 1300, .55, {1.1e6, 4.5, .23}, 0, .00023};
    const auto startAcross = example.firstString * spacing - sweepMargin;
    const auto endAcross = example.lastString * spacing + sweepMargin;
    const auto handCenter = .5 * (example.firstString + example.lastString) * spacing;
    const auto padSpan = .5 * (example.lastString - example.firstString) * spacing + .0015;
    const auto addedTime = .0055 * (example.lastString - example.firstString - 2);
    constexpr double pickRest = -.0032;
    std::vector tools{vg::Tool{bevel, {pickRest, startAcross - example.downBackswing}}};
    constexpr std::array fingerPositions{indexX, indexX + .028, indexX + .052};
    for (std::size_t i = 0; i < fingerPositions.size(); ++i)
        tools.push_back({mutePad(example.pad, padSpan, i == 0), {leftHome, handCenter}});
    auto padHeight = -.00242;
    if (example.pad == PadProfile::wide) padHeight = -.00231;
    if (example.pad == PadProfile::yielding) padHeight = -.00210;
    struct Hit {
        double time = -1;
        double peak = 0;
        double pickAcrossSpeed = 0;
        std::array<double, 3> fingerLoads{};
        int fret = -1;
    };
    std::vector<std::array<Hit, strings>> hits(example.strokes.size());
    int unconverged = 0;
    std::vector<double> strokeTimes(example.strokes.size(), funkLead);
    for (std::size_t i = 1; i < strokeTimes.size(); ++i) {
        const auto interval = i == 1 && example.firstStrokeInterval > 0
            ? example.firstStrokeInterval : example.strokeSpacing;
        strokeTimes[i] = strokeTimes[i - 1] + interval;
    }
    const auto strokeAt = [&](double time) {
        const auto end = std::upper_bound(strokeTimes.begin() + 1, strokeTimes.end(), time);
        return static_cast<std::size_t>(end - strokeTimes.begin() - 1);
    };
    const auto endTail = example.strokes.ends_with('o') ? example.openTail : .18;
    const auto finalStroke = strokeTimes.back();
    const auto count = static_cast<int>(rate * (finalStroke + example.strokeSpacing + endTail));
    std::vector<float> signal;
    std::optional<TeleDemo> tele;
    if (example.telecaster) tele.emplace(guitar, rate, count);
    else signal.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double time = static_cast<double>(i) / rate;
        const auto stroke = strokeAt(time);
        const auto start = strokeTimes[stroke];
        const bool down = stroke % 2 == 0;
        const auto kind = example.strokes[stroke];
        const auto earlyDown = stroke == 0 && example.downBackswing > 0;
        const auto height = kind == 'a' ? .00012 :
                            kind == 'x' ? -.000070 :
                            kind == 'o' ? -.00019 : pickRest;
        const vg::rightHand::Stroke pickStroke{.539,
            down ? startAcross - (earlyDown ? example.downBackswing : 0) : endAcross,
            down ? endAcross : startAcross, pickRest, height,
            {earlyDown ? start - .013 : start, earlyDown ? .053 : (down ? .021 : .024) + addedTime},
            {start - .024, .022, .027 + addedTime, .022}, {}, {start - .020, .017},
            down ? -.34 : .39, down ? .39 : -.34};
        std::array targets{
            vg::rightHand::stroke(time, pickStroke),
            vg::ToolTarget{}, vg::ToolTarget{}, vg::ToolTarget{}};
        const auto openPrepare = example.downBackswing > 0 ? .090 : .053;
        if (example.evenOpen && time >= finalStroke - openPrepare) {
            // In the air between strokes, switch to the approved round-tip
            // open-sweep fixture. The string and circuit states continue.
            tools[0].spec = pick;
            targets[0] = openSweep(time, finalStroke, example.openTilt, example.downBackswing);
        }
        const auto next = strokeAt(time + .0431);
        const auto accentTime = strokeTimes[next];
        const auto preparingOpen = example.strokes[next] == 'o';
        const auto handMotion = preparingOpen ? move(time, accentTime - .043, .026, 0, 1) :
                                example.strokes[next] == 'a' ? pulse(time, accentTime - .043, .028, .046, .023)
                                                             : Ramp{0, 0};
        for (std::size_t j = 0; j < fingerPositions.size(); ++j) {
            const auto canMute = static_cast<int>(j) < example.dampingFingers;
            const auto preRoll = vg::leftHand::contact(time,
                {fingerPositions[j], handCenter, leftHome, canMute ? padHeight : leftHome, {.020, .046}});
            const auto destination = !preparingOpen && j == 0 ? -.00019 : leftHome;
            targets[j + 1] = {fingerPositions[j],
                {std::lerp(preRoll.position.down, destination, handMotion.value), handCenter},
                {preRoll.velocity.down * (1 - handMotion.value)
                 + handMotion.velocity * (destination - preRoll.position.down), 0}};
        }
        const auto result = guitar.step(tools, targets);
        if (!result.front().contactConverged) ++unconverged;
        if (tele) tele->step(guitar);
        auto sum = magneticPickup ? magneticPickup->step(guitar) : 0;
        for (std::size_t s = 0; s < strings; ++s) {
            const auto& string = guitar.string(s);
            if (!tele && !magneticPickup) {
                const auto sensed = string.averageVelocity(wire.length - .047, .008);
                sum += pickups[s].tick(sensed.down * .060 + sensed.across * .013);
            }
            const auto force = string.toolNormalLoad(0);
            if (force <= .003) continue;
            auto& hit = hits[stroke][s];
            hit.peak = std::max(force, hit.peak);
            if (hit.time >= 0) continue;
            hit.time = time;
            hit.pickAcrossSpeed = std::abs(tools[0].velocity.across);
            hit.fret = result[s].supportingFret;
            for (std::size_t f = 0; f < fingerPositions.size(); ++f)
                hit.fingerLoads[f] = string.toolNormalLoad(f + 1);
        }
        if (!tele) signal.push_back(static_cast<float>(sum));
    }
    const auto file = folder / example.name;
    if (tele) tele->write(folder, rate);
    else writeWave(file.string() + ".wav", signal, static_cast<std::uint32_t>(rate));
    std::ofstream trace(file.string() + ".csv");
    trace << "stroke,action,direction,string,hit_s,peak_N,fret_at_hit,index_N,middle_N,ring_N,pick_across_m_s\n";
    for (std::size_t stroke = 0; stroke < hits.size(); ++stroke) {
        for (std::size_t s = 0; s < strings; ++s) {
            const auto hit = hits[stroke][s];
            if (hit.time < 0) continue;
            trace << stroke + 1 << ',' << example.strokes[stroke] << ',' << (stroke % 2 == 0 ? "down" : "up")
                  << ',' << strings - s << ',' << hit.time << ',' << hit.peak << ',' << hit.fret;
            for (const auto force : hit.fingerLoads) trace << ',' << force;
            trace << ',' << hit.pickAcrossSpeed << '\n';
        }
    }
    std::cout << example.name << " unconverged=" << unconverged << '\n';
}

void mutedStrokeTake(const std::filesystem::path& folder, std::string_view name, bool down, double onset,
                     int rate, std::size_t modes, bool modelHands = false) {
    vg::Guitar guitar(rate, modes, sixStrings(true, GuitarRevision::instrument));
    const auto bridgePoles = telePoles(true);
    const auto neckPoles = telePoles(false);
    vg::MagneticPickupSource bridge(guitar, bridgePoles, rate), neck(guitar, neckPoles, rate);
    vg::TeleCircuit circuit({}, rate);
    constexpr double center = 2.5 * spacing;
    constexpr double low = -sweepMargin;
    constexpr double high = 5 * spacing + sweepMargin;
    constexpr double home = -.0032;
    const vg::rightHand::Stroke stroke{.539, down ? low : high, down ? high : low, home, -.000070,
        {onset, down ? .0375 : .0405}, {onset - .024, .022, .0435, .022}, {}, {onset - .020, .017},
        down ? -.34 : .39, down ? .39 : -.34};
    constexpr vg::ToolSpec bevel{.00024, .00024, 1300, .55, {1.1e6, 4.5, .23}, 0, .00023};
    std::vector tools{vg::Tool{bevel, {home, stroke.fromAcross}}};
    std::array<vg::leftHand::Contact, 3> fingers;
    for (std::size_t i = 0; i < fingers.size(); ++i) {
        fingers[i] = {indexX + .026 * i, center, leftHome, -.00210, {onset - .095, .046}};
        tools.push_back({mutePad(PadProfile::yielding, center + .0015, i == 0), {leftHome, center}});
    }
    std::array<vg::ToolTarget, 4> targets;
    std::optional<HandLab> hand;
    if (modelHands) hand.emplace(tools);
    struct Hit { double at = -1, force = 0; int fret = -1; std::array<double, 3> padLoads{}; };
    std::array<Hit, 6> hits;
    std::vector<float> audio;
    const auto length = static_cast<int>((onset + .290) * rate);
    audio.reserve(length);
    int unconverged = 0;
    for (int sample = 0; sample < length; ++sample) {
        const auto time = static_cast<double>(sample) / rate;
        vg::mutedStrum(time, stroke, fingers, targets);
        if (hand) {
            constexpr std::array sides{true, true, true};
            hand->fret(std::span(targets).subspan(1), sides);
            hand->pickAt(targets[0]);
        }
        const auto results = hand ? hand->step(guitar) : guitar.step(tools, targets);
        unconverged += !results.front().contactConverged;
        audio.push_back(static_cast<float>(circuit.step(bridge.step(guitar), neck.step(guitar),
                                                        {vg::TelePosition::parallel, 1, 1})));
        for (std::size_t i = 0; i < hits.size(); ++i) {
            const auto force = hand ? hand->load(guitar, i, 0) : guitar.string(i).toolNormalLoad(0);
            auto& hit = hits[i];
            hit.force = std::max(hit.force, force);
            if (hit.at >= 0 || force < .003) continue;
            hit.at = time;
            hit.fret = results[i].supportingFret;
            for (std::size_t finger = 0; finger < fingers.size(); ++finger)
                hit.padLoads[finger] = hand ? hand->load(guitar, i, finger + 1) : guitar.string(i).toolNormalLoad(finger + 1);
        }
    }
    const auto file = folder / name;
    writeWave(file.string() + ".wav", audio, static_cast<std::uint32_t>(rate));
    std::ofstream trace(file.string() + ".csv");
    trace << "string,hit_s,peak_N,fret,index_N,middle_N,ring_N\n";
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const auto& hit = hits[i];
        trace << hits.size() - i << ',' << hit.at << ',' << hit.force << ',' << hit.fret;
        for (const auto force : hit.padLoads) trace << ',' << force;
        trace << '\n';
    }
    std::cout << name << " unconverged=" << unconverged << '\n';
    if (unconverged != 0) throw std::runtime_error("Muted stroke failed to converge");
}

enum class Technique { hammer, pull, barre, slideUp, slideDown, finger, leftTap, rightTap };

double fretCoordinate(double fret) { return wire.length * (1 - std::exp2(-fret / 12)); }
double fingerHeight(double x) {
    const auto fraction = x / wire.length;
    return std::lerp(.00035, .0034, fraction) + .00007 * std::sin(std::numbers::pi * fraction)
           - finger.radius + .00132;
}

vg::ToolTarget fretFinger(double time, int fret, double across, double start, double travel,
                          double extraDepth = 0, double setback = .0065) {
    const auto x = fretCoordinate(fret) - setback;
    return vg::leftHand::contact(time, {x, across, leftHome, fingerHeight(x) + extraDepth, {start, travel}});
}

void phraseTake(const std::filesystem::path& folder, int rate, std::size_t modes, bool varied) {
    using namespace vg::performance;
    constexpr std::array attacks{.25, .45, .65, .85, 1.01, 1.13, 1.25, 1.37, 1.57, 1.77};
    constexpr std::array shape{-1, 3, 2, 0, 3, 3};
    constexpr std::array strings{2, 1, 4, 5};
    constexpr std::array fingerForString{0, 2, 1, 0, 3, 4};
    auto leftAnatomy = vg::HandAnatomy::fretting();
    for (std::size_t i = 1; i < vg::fingerCount; ++i) {
        auto pad = finger;
        pad.gripStiffness = 6200;
        pad.gripDamping = 7;
        leftAnatomy.fingers[i].pad = pad;
    }
    const auto cue = [&](double earliest, double aim, int shift) {
        FrettingCue command{earliest, aim, {}, {}};
        for (const auto s : strings) {
            const auto x = fretCoordinate(shape[s] + shift) - .0056;
            command.tips[fingerForString[s]] = vg::HandPoint{x, fingerHeight(x) - .00025, s * spacing};
        }
        command.wrist = {.092 + fretCoordinate(2 + shift) - fretCoordinate(2), .020, .083};
        return command;
    };
    const std::array changes{cue(-.16, .15, 0), cue(.73, .84, 1), cue(1.068, 1.13, 0),
                             cue(1.447, 1.55, 1)};
    const FrettingPhrase left(changes);

    auto rightAnatomy = vg::HandAnatomy::picking();
    rightAnatomy.pick = LabStrum::pick;
    rightAnatomy.pick.gripStiffness = 2800;
    rightAnatomy.pick.gripDamping = .30;
    std::vector<PhraseStrum> strokes;
    for (std::size_t i = 0; i < attacks.size(); ++i) {
        const auto first = spacing;
        const auto last = 5 * spacing;
        const auto motionStart = attacks[i] - .006;
        constexpr double angle = -23 * std::numbers::pi / 180;
        vg::rightHand::Stroke geometry{.492, first - .0065, last + .0055, -.006,
            .00048 - LabStrum::pick.radius - LabStrum::pick.edgeHalfLength * std::cos(angle),
            {motionStart, .053}, {motionStart - .014, .014, .054, .016}};
        geometry.fromAngle = geometry.toAngle = angle;
        geometry.axialTravel = .038;
        strokes.push_back({geometry, {first, last, 4, attacks[i], .041, varied ? .80 : 0., 8642, .0045},
                           .007});
    }
    const PickPhrase right(strokes);
    auto setup = sixStrings(true, GuitarRevision::instrument);
    const auto wires = LabStrum::restingWires(setup, shape);
    vg::Guitar guitar(rate, modes, std::move(setup));
    HandLab hand(leftAnatomy, rightAnatomy);
    vg::MagneticPickupSource pickup(guitar, telePoles(false), rate);
    vg::TeleCircuit circuit({}, rate);
    const auto file = folder / (varied ? "phrase-conditioned" : "phrase-fixed");
    std::ofstream trace(file.string() + ".csv");
    trace << "time,string,fret,pick_N,pad_N,pad_x,pad_x_m_s,converged\n";
    std::array<double, 6> pastX{};
    std::vector<float> audio;
    int failures = 0;
    const auto traceStride = rate / 8000;
    for (int i = -rate / 5; i < static_cast<int>(2.8 * rate); ++i) {
        const auto time = static_cast<double>(i) / rate;
        hand.left = left.at(time);
        auto pickGoal = right.at(time);
        LabStrum::followWires(pickGoal, wires, wire.length);
        hand.pickAt(pickGoal);
        const auto state = hand.step(guitar);
        const auto out = circuit.step(0, pickup.step(guitar), {vg::TelePosition::neck, 1, 1});
        const auto converged = std::ranges::all_of(state, [](const auto& s) { return s.contactConverged; });
        if (!converged) ++failures;
        if (i < 0) continue;
        audio.push_back(static_cast<float>(out));
        if (i % traceStride != 0) continue;
        for (std::size_t s = 0; s < state.size(); ++s) {
            const auto slot = fingerForString[s];
            const auto point = slot > 0 ? hand.hands.left().fingers()[slot].points.back() : vg::HandPoint{};
            const auto speed = slot > 0 && i > 0 ? (point.x - pastX[s]) * rate / traceStride : 0.;
            trace << time << ',' << 6 - s << ',' << state[s].supportingFret << ','
                  << hand.load(guitar, s, 0) << ',' << (slot > 0 ? hand.load(guitar, s, slot) : 0.)
                  << ',' << point.x << ',' << speed << ',' << converged << '\n';
            if (slot > 0) pastX[s] = point.x;
        }
    }
    writeWave(file.string() + ".wav", audio, rate);
    if (failures != 0) throw std::runtime_error("Phrase contacts failed to converge");
}

struct FretPress {
    double landingSeconds;
    double holdNewtons;
    vg::leftHand::FretHold hold{};

    vg::ToolTarget step(double time, double start, int fret, double across, const vg::Tool& tool,
                        double stepSeconds) {
        const auto x = fretCoordinate(fret) - .0065;
        constexpr double poised = -finger.radius - .00035;
        const auto seated = fingerHeight(x) - .00104;
        return hold.step(time, {x, across, leftHome, seated, {start, landingSeconds}}, poised,
                         {start - .060, .055}, {holdNewtons}, tool.stringReaction, stepSeconds);
    }
};

vg::ToolTarget singlePick(double time, double onset, double playingDepth = .00017) {
    return vg::rightHand::stroke(time, {.536, -.0028, .0036, -.006, playingDepth, {onset, .014},
                                       {onset - .024, .020, .030, .027}});
}

vg::ToolTarget fingerLanding(double time, int fret, double start, double duration, double depth) {
    const auto x = fretCoordinate(fret) - .0038;
    constexpr double poised = -finger.radius - .00035;
    return vg::leftHand::land(time, {x, 0, leftHome, fingerHeight(x) + depth, {start, duration}},
                             poised, {start - .055, .049});
}

vg::ToolTarget barreStroke(double time, double start) {
    return vg::rightHand::stroke(time, {.537, -.0045, .057, -.006, .00038, {start, .030},
                                       {start - .036, .024, .044, .024}, .004});
}

void fretPressTake(const std::filesystem::path& folder, std::string_view name, FretPress press,
                   int rate, std::size_t modes, bool modelHands = false) {
    auto strings = sixStrings(true, GuitarRevision::instrument);
    auto third = std::move(strings[3]);
    third.origin = {};
    vg::Guitar guitar(rate, modes, {std::move(third)});
    const auto poles = telePoles(true);
    vg::MagneticPickupSource source(guitar, std::span(poles).subspan(3, 1), rate);
    vg::TeleCircuit circuit({}, rate);
    auto pad = finger;
    pad.gripStiffness = 6500;
    pad.gripDamping = 5.5;
    std::array tools{vg::Tool{pad, {leftHome, 0}}, vg::Tool{pick, {-.006, -.0028}}};
    const std::array handTools{tools[1], tools[0]};
    std::optional<HandLab> hand;
    if (modelHands) hand.emplace(handTools);
    const auto file = folder / name;
    std::ofstream trace(file.string() + ".csv");
    trace << "time_s,fret,finger_N,goal_N,pick_N,converged\n";
    std::vector<float> audio;
    const auto length = static_cast<int>(1.5 * rate);
    audio.reserve(length);
    int unconverged = 0;
    const auto stepSeconds = 1. / rate;
    for (int sample = 0; sample < length; ++sample) {
        const auto time = sample * stepSeconds;
        const auto& padTool = hand ? hand->tool(1) : tools[0];
        const std::array targets{press.step(time, .160, 5, 0, padTool, stepSeconds), singlePick(time, .720)};
        if (hand) {
            hand->fret(std::span(targets).first(1));
            hand->pickAt(targets[1]);
        }
        const auto& result = (hand ? hand->step(guitar) : guitar.step(tools, targets)).front();
        unconverged += !result.contactConverged;
        audio.push_back(static_cast<float>(circuit.step(source.step(guitar), 0, {})));
        if (sample % (rate / 6000) == 0)
            trace << time << ',' << result.supportingFret << ',' << -padTool.stringReaction.down << ','
                  << press.holdNewtons << ',' << (hand ? hand->load(guitar, 0, 0) : guitar.string(0).toolNormalLoad(1))
                  << ',' << result.contactConverged << '\n';
    }
    writeWave(file.string() + ".wav", audio, static_cast<std::uint32_t>(rate));
    std::cout << name << " unconverged=" << unconverged << '\n';
    if (unconverged != 0) throw std::runtime_error("Fret press contact did not converge");
}

void bendTake(const std::filesystem::path& folder, std::string_view name, double semitones,
              int rate, std::size_t modes, bool modelHands = false) {
    constexpr int fret = 12;
    constexpr std::size_t played = 3;
    constexpr std::size_t neighbor = 2;
    constexpr std::array stringGauge{46., 36., 26., 17., 13., 10.};
    auto strings = sixStrings(true, GuitarRevision::instrument);
    const auto spec = strings[played].wire;
    constexpr double nutSpacing = .0071;
    // The wire can microslip along the metal crown as the fingertip pushes it.
    for (std::size_t i = 0; i < strings.size(); ++i) {
        const auto fromCenter = static_cast<double>(i) - 2.5;
        strings[i].origin.across = 2.5 * spacing + fromCenter * nutSpacing;
        strings[i].acrossSlope = fromCenter * (spacing - nutSpacing) / spec.length;
        strings[i].contactRadius = stringGauge[i] * .0000254 * .5;
        for (auto& crown : strings[i].frets) crown.material.tangentialResistance = 5.0;
    }
    vg::Guitar guitar(rate, modes, std::move(strings));
    const auto bridgePoles = telePoles(true);
    const auto neckPoles = telePoles(false);
    vg::MagneticPickupSource bridge(guitar, bridgePoles, rate, vg::PickupCoverage::adjacentPoles);
    vg::MagneticPickupSource neck(guitar, neckPoles, rate, vg::PickupCoverage::adjacentPoles);
    auto singleBridgePoles = bridgePoles;
    auto singleNeckPoles = neckPoles;
    for (std::size_t i = 0; i < stringGauge.size(); ++i) {
        if (i == played) continue;
        singleBridgePoles[i].magneticWeight = singleNeckPoles[i].magneticWeight = 0;
    }
    vg::MagneticPickupSource singleBridge(guitar, singleBridgePoles, rate);
    vg::MagneticPickupSource singleNeck(guitar, singleNeckPoles, rate);
    vg::TeleCircuit playedCircuit({}, rate), neighborCircuit({}, rate), singleCircuit({}, rate), bridgeCircuit({}, rate);
    constexpr vg::TeleControls controls{vg::TelePosition::parallel, 1, 1};
    auto pad = finger;
    pad.gripStiffness = 10500;
    pad.gripDamping = 8.0;
    pad.acrossHalfLength = .0016;
    pad.material.friction = .95;
    FretPress press{.092, 9.5};
    const auto x = fretCoordinate(fret) - .0065;
    const auto acrossHome = guitar.stringOrigin(played, x).across;
    const auto pickAcross = guitar.stringOrigin(played, .536).across;
    std::array tools{vg::Tool{pad, {leftHome, acrossHome}}, vg::Tool{pick, {-.006, pickAcross - .0028}}};
    const std::array handTools{tools[1], tools[0]};
    std::optional<HandLab> hand;
    if (modelHands) hand.emplace(handTools);
    const auto stepSeconds = 1. / rate;
    const auto length = static_cast<int>(1.65 * rate);
    const auto preparation = static_cast<int>(.68 * rate);
    const auto file = folder / name;
    std::ofstream trace(file.string() + ".csv");
    trace << "time_s,fret,finger_N,side_N,pick_N,target_across_m,string_across_m,tension_N,converged,"
             "g_d_contact_N,d_across_m,d_energy_J,d_finger_N,g_bridge_down_m,g_bridge_across_m,"
             "g_neck_down_m,g_neck_across_m\n";
    std::vector<float> audio, playedAudio, otherAudio, pairedAudio, bridgeAudio;
    audio.reserve(length);
    playedAudio.reserve(length);
    otherAudio.reserve(length);
    pairedAudio.reserve(length);
    bridgeAudio.reserve(length);
    int unconverged = 0;
    double pickDepth = .0005;
    double settledTension = guitar.string(played).tension();
    vg::leftHand::Bend bend({semitones, {.300, .218}, {.830, .228}}, settledTension);
    const auto fingerProbe = guitar.string(played).prepareDisplacementTap(x);
    const auto neighborProbe = guitar.string(neighbor).prepareDisplacementTap(x);
    const auto pickProbe = guitar.string(played).prepareDisplacementTap(.536);
    const auto bridgeProbe = guitar.string(played).prepareDisplacementTap(bridgePoles[played].x);
    const auto neckProbe = guitar.string(played).prepareDisplacementTap(neckPoles[played].x);
    for (int sample = -preparation; sample < length; ++sample) {
        const auto time = sample * stepSeconds;
        const auto cross = bend.step(time, stepSeconds);
        const auto& padTool = hand ? hand->tool(1) : tools[0];
        auto target = press.step(time, -.61, fret, acrossHome + cross.value, padTool, stepSeconds);
        target.velocity.across = cross.velocity;
        if (sample == 0) {
            pickDepth = guitar.string(played).displacement(pickProbe).down + .00025;
            bend.prepare(spec, x, settledTension, pad.gripStiffness);
        }
        auto pickTarget = singlePick(time, .165, pickDepth);
        pickTarget.position.across += pickAcross;
        const std::array targets{target, pickTarget};
        if (hand) {
            hand->fret(std::span(targets).first(1));
            hand->pickAt(pickTarget);
        }
        const auto results = hand ? hand->step(guitar) : guitar.step(tools, targets);
        const auto& result = results[played];
        bend.observe(result.instantaneousTension, stepSeconds);
        unconverged += !result.contactConverged;
        std::array<double, stringGauge.size()> bridgeEmf, neckEmf;
        const auto allBridge = bridge.step(guitar, bridgeEmf);
        const auto allNeck = neck.step(guitar, neckEmf);
        const auto playedVoltage = playedCircuit.step(bridgeEmf[played], neckEmf[played], controls);
        const auto othersVoltage = neighborCircuit.step(allBridge - bridgeEmf[played], allNeck - neckEmf[played], controls);
        const auto pairedVoltage = singleCircuit.step(singleBridge.step(guitar), singleNeck.step(guitar), controls);
        const auto bridgeVoltage = bridgeCircuit.step(allBridge, 0, {});
        if (sample < 0) {
            settledTension = result.instantaneousTension;
            continue;
        }
        audio.push_back(static_cast<float>(playedVoltage + othersVoltage));
        playedAudio.push_back(static_cast<float>(playedVoltage));
        otherAudio.push_back(static_cast<float>(othersVoltage));
        pairedAudio.push_back(static_cast<float>(pairedVoltage));
        bridgeAudio.push_back(static_cast<float>(bridgeVoltage));
        if (sample % (rate / 6000) == 0) {
            const auto bridgeMotion = guitar.string(played).displacement(bridgeProbe);
            const auto neckMotion = guitar.string(played).displacement(neckProbe);
            trace << time << ',' << result.supportingFret << ',' << -padTool.stringReaction.down << ','
                  << -padTool.stringReaction.across << ','
                  << (hand ? hand->load(guitar, played, 0) : guitar.string(played).toolNormalLoad(1)) << ','
                  << cross.value << ',' << guitar.string(played).displacement(fingerProbe).across << ','
                  << result.instantaneousTension << ',' << result.contactConverged << ','
                  << guitar.wireContactLoad(played, neighbor) << ','
                  << guitar.string(neighbor).displacement(neighborProbe).across << ','
                  << results[neighbor].stringEnergy << ','
                  << (hand ? hand->load(guitar, neighbor, 1) : guitar.string(neighbor).toolNormalLoad(0)) << ','
                  << bridgeMotion.down << ',' << bridgeMotion.across << ',' << neckMotion.down << ','
                  << neckMotion.across << '\n';
        }
    }
    writeWave(file.string() + ".wav", audio, static_cast<std::uint32_t>(rate));
    writeWave(file.string() + "-g-string.wav", playedAudio, static_cast<std::uint32_t>(rate));
    writeWave(file.string() + "-other-strings.wav", otherAudio, static_cast<std::uint32_t>(rate));
    writeWave(file.string() + "-paired-g.wav", pairedAudio, static_cast<std::uint32_t>(rate));
    writeWave(file.string() + "-bridge.wav", bridgeAudio, static_cast<std::uint32_t>(rate));
    std::cout << name << " target travel=" << bend.travel() * 1000 << " mm, unconverged=" << unconverged << '\n';
}

void techniqueTake(const std::filesystem::path& folder, std::string_view name, Technique action,
                   int rate, std::size_t modes, bool pickupStudy = false, bool modelHands = false) {
    const bool chord = action == Technique::barre;
    const bool sliding = action == Technique::slideUp || action == Technique::slideDown;
    const bool hammer = action == Technique::hammer;
    const bool pull = action == Technique::pull;
    const bool leftTap = action == Technique::leftTap;
    const bool rightTap = action == Technique::rightTap;
    const bool initiallyFretted = chord || hammer || pull;
    auto setup = sixStrings(true, GuitarRevision::instrument);
    const auto playingSweep = chord && modelHands;
    constexpr std::array barreFrets{1, 3, 3, 2, 1, 1};
    const auto strumWires = playingSweep ? LabStrum::restingWires(setup, barreFrets)
                                        : std::vector<LabStrum::RestingWire>{};
    const auto modeledStroke = LabStrum::profile(-.0045, .057, .310, .077, -.0045, .057);
    auto poles = telePoles(true);
    std::vector<int> stringNumbers{6, 5, 4, 3, 2, 1};
    if (!chord) {
        auto third = std::move(setup[3]);
        third.origin = {};
        if (sliding) {
            // Allow contact microslip as successive fret crowns share load.
            for (auto& fret : third.frets) fret.material.tangentialResistance = 5.0;
        }
        setup.clear();
        setup.push_back(std::move(third));
        poles[0] = poles[3];
        stringNumbers = {3};
    }
    vg::Guitar guitar(rate, modes, std::move(setup));
    vg::MagneticPickupSource source(guitar, std::span(poles).first(guitar.stringCount()), rate);
    vg::TeleCircuit circuit({}, rate);
    auto stoppingFinger = finger;
    stoppingFinger.gripStiffness = 6500;
    stoppingFinger.gripDamping = 5.5;
    auto indexFinger = stoppingFinger;
    if (sliding) {
        indexFinger.acrossHalfLength = .0018;
        indexFinger.material.tangentialResistance = 1.4;
    }
    if (chord) {
        indexFinger.acrossHalfLength = 2.5 * spacing + .0015;
        indexFinger.gripStiffness = 26000;
    }
    auto pickingFinger = finger;
    pickingFinger.gripStiffness = 1900;
    pickingFinger.axialHalfLength = .003;
    pickingFinger.material = {1.1e6, 95, .55, .44, true};
    auto landingFinger = stoppingFinger;
    landingFinger.gripStiffness = 4900;
    landingFinger.gripDamping = 7.5;
    landingFinger.acrossHalfLength = .0013;
    landingFinger.material.tangentialResistance = 1.5;
    constexpr double pickStart = -.0028;
    constexpr double pickHome = -.006;
    constexpr double indexAcross = 2.5 * spacing;
    constexpr double slideSetback = .0035;
    constexpr double highFretDepth = .00018;
    const auto slideDepthSlope = highFretDepth / (fretCoordinate(9) - fretCoordinate(5));
    std::array tools{
        vg::Tool{playingSweep ? LabStrum::pick : pick, {pickHome, chord ? -.0045 : pickStart}},
        vg::Tool{indexFinger, {leftHome, chord ? indexAcross : 0}},
        vg::Tool{hammer || leftTap ? landingFinger : stoppingFinger, {leftHome, chord ? 3 * spacing : 0}},
        vg::Tool{stoppingFinger, {leftHome, chord ? spacing : 0}},
        vg::Tool{stoppingFinger, {leftHome, chord ? 2 * spacing : 0}},
        vg::Tool{rightTap ? landingFinger : pickingFinger,
                 {leftHome, action == Technique::finger ? -.0043 : 0}},
    };
    std::optional<HandLab> hand;
    if (modelHands) hand.emplace(tools);
    const auto tool = [&](std::size_t i) -> const vg::Tool& { return hand ? hand->tool(i) : tools[i]; };
    const auto file = folder / name;
    std::ofstream trace(file.string() + ".csv");
    trace << "time_s,string,fret,energy_J,pick_N,index_N,middle_N,ring_N,little_N,right_finger_N,"
             "middle_side_N,index_x_m,converged\n";
    std::vector<float> audio;
    const auto length = static_cast<int>(1.1 * rate);
    std::optional<TeleDemo> study;
    if (pickupStudy) study.emplace(guitar, rate, length, true);
    audio.reserve(length);
    int unconverged = 0;
    const auto preparation = initiallyFretted ? static_cast<int>(.85 * rate) : 0;
    FretPress indexPress{.090, chord ? 17. : 3.2};
    FretPress middlePress{.087, 3.3};
    FretPress ringPress{.094, 3.3};
    FretPress littlePress{.095, 3.3};
    const auto stepSeconds = 1. / rate;
    for (int sample = -preparation; sample < length; ++sample) {
        const auto time = static_cast<double>(sample) / rate;
        std::array<vg::ToolTarget, 6> targets;
        targets.fill({hand ? -1. : .540, {leftHome, 0}, {}});
        const auto initialPick = hammer || pull || sliding;
        if (initialPick) {
            targets[0] = singlePick(time, .165);
            if (sliding) {
                const auto descending = action == Technique::slideDown;
                targets[1] = fretFinger(time, descending ? 9 : 5, 0, .042, .067,
                                        descending ? highFretDepth : 0, slideSetback);
            } else {
                targets[1] = indexPress.step(time, -.76, 5, 0, tool(1), stepSeconds);
            }
        }
        switch (action) {
            case Technique::hammer:
                targets[2] = fingerLanding(time, 7, .277, .020, -.00030);
                break;
            case Technique::pull: {
                const auto held = fretFinger(time, 7, 0, -.75, .60);
                targets[2] = vg::leftHand::pullOff(time, held, {{.278, .023}, {.284, .027}, .00115, leftHome});
                break;
            }
            case Technique::slideUp:
            case Technique::slideDown: {
                const auto destination = action == Technique::slideUp ? 9 : 5;
                if (time >= .378) {
                    const vg::leftHand::Slide motion{targets[1].x, fretCoordinate(destination) - slideSetback, 0,
                                                     {.402, .215}, {.378, .024, .215, .025}, .00032};
                    targets[1] = vg::leftHand::slide(time, motion, [&](double x) {
                        const auto slope = (fingerHeight(x + .00001) - fingerHeight(x - .00001)) / .00002;
                        const auto extraDepth = slideDepthSlope * (x - (fretCoordinate(5) - slideSetback));
                        return vg::leftHand::ContactHeight{fingerHeight(x) + extraDepth, slope + slideDepthSlope};
                    });
                }
                break;
            }
            case Technique::barre: {
                targets[1] = indexPress.step(time, -.77, 1, indexAcross, tool(1), stepSeconds);
                targets[2] = middlePress.step(time, -.73, 2, 3 * spacing, tool(2), stepSeconds);
                targets[3] = ringPress.step(time, -.71, 3, spacing, tool(3), stepSeconds);
                targets[4] = littlePress.step(time, -.69, 3, 2 * spacing, tool(4), stepSeconds);
                if (playingSweep) {
                    targets[0] = vg::rightHand::stroke(time, modeledStroke);
                    LabStrum::followWires(targets[0], strumWires, wire.length);
                } else {
                    targets[0] = barreStroke(time, .310);
                }
                break;
            }
            case Technique::finger: {
                targets[5] = vg::rightHand::stroke(time, {.516, -.0043, .0045, leftHome, -.00240,
                                                          {.167, .026}, {.112, .050, .029, .023}});
                break;
            }
            case Technique::leftTap:
                targets[2] = fingerLanding(time, 7, .177, .025, -.00042);
                break;
            case Technique::rightTap:
                targets[5] = fingerLanding(time, 12, .177, .029, -.00036);
                break;
        }
        if (hand) {
            const std::array sides{chord};
            hand->fret(std::span(targets).subspan(1, 4), sides);
            if (targets[5].x > 0) hand->fingerAt(targets[5]);
            else hand->pickAt(targets[0]);
        }
        const auto results = hand ? hand->step(guitar) : guitar.step(tools, targets);
        if (std::ranges::any_of(results, [](const auto& result) { return !result.contactConverged; }))
            ++unconverged;
        if (study) study->step(guitar, sample >= 0);
        const auto voltage = study ? 0 : circuit.step(source.step(guitar), 0, {});
        if (sample < 0) continue;
        if (!study) audio.push_back(static_cast<float>(voltage));
        if (sample % (rate / 6000) != 0) continue;
        for (std::size_t s = 0; s < results.size(); ++s) {
            trace << time << ',' << stringNumbers[s] << ',' << results[s].supportingFret << ','
                  << results[s].stringEnergy;
            for (std::size_t i = 0; i < tools.size(); ++i)
                trace << ',' << (hand ? hand->load(guitar, s, i) : guitar.string(s).toolNormalLoad(i));
            trace << ',' << tool(2).stringReaction.across << ',' << targets[1].x
                  << ',' << results[s].contactConverged << '\n';
        }
    }
    if (study) study->write(folder, rate);
    else writeWave(file.string() + ".wav", audio, static_cast<std::uint32_t>(rate));
    std::cout << name << " unconverged=" << unconverged << '\n';
}

enum class HandSound { pick, palm, dead, harmonic, pinch, pinchReference, release, buzz, openStrum };

void handSoundTake(const std::filesystem::path& folder, std::string_view name, HandSound action,
                   int rate, std::size_t modes) {
    constexpr auto contact = vg::HandContact::index;
    constexpr auto pinchFret = 12;
    constexpr double pinchOffset = .014;
    const bool palm = action == HandSound::palm || action == HandSound::dead;
    const bool pinch = action == HandSound::pinch || action == HandSound::pinchReference;
    const bool strum = action == HandSound::openStrum;
    auto setup = sixStrings(true, GuitarRevision::instrument);
    const auto strumWires = strum ? LabStrum::restingWires(setup) : std::vector<LabStrum::RestingWire>{};
    const auto openStroke = LabStrum::profile(-.0045, .057, .165, .077, -.0045, .057);
    std::vector poles{telePoles(true)[3]};
    if (strum) {
        const auto allPoles = telePoles(true);
        poles.assign(allPoles.begin(), allPoles.end());
    } else {
        auto third = std::move(setup[3]);
        third.origin = {};
        if (action == HandSound::buzz) {
            third.frets = vg::String::frets(wire.length, 22, .00002, .00025, 0, steelFret);
            modelFretCrowns(third.frets);
        }
        setup = {std::move(third)};
    }
    vg::Guitar guitar(rate, modes, std::move(setup));
    vg::MagneticPickupSource source(guitar, poles, rate);
    vg::TeleCircuit circuit({}, rate);
    auto right = vg::HandAnatomy::picking();
    if (strum) right.pick = LabStrum::pick;
    right.fingers[0].pad.material = {1.0e6, 470, .70, 1.10, true};
    HandLab motion(vg::HandAnatomy::fretting(), right);
    auto& hands = motion.hands;
    vg::HandInput fretting{}, picking{};
    const auto file = folder / name;
    std::ofstream trace(file.string() + ".csv");
    trace << "time_s,string,fret,pick_N,index_N,palm_N,thumb_N,converged\n";
    std::vector<float> audio;
    const auto length = static_cast<int>((strum ? 2.4 : 1.1) * rate);
    const auto frettedStart = fretCoordinate(pinchFret);
    const auto node = std::lerp(frettedStart, wire.length, .75);
    const auto pickProbe = guitar.string(0).prepareDisplacementTap(pinch ? node - pinchOffset : .536);
    const auto thumbProbe = guitar.string(0).prepareDisplacementTap(node);
    auto pickDepth = .00017;
    double thumbDepth = 0;
    audio.reserve(length);
    for (int sample = 0; sample < length; ++sample) {
        const auto time = static_cast<double>(sample) / rate;
        if (sample == static_cast<int>(.139 * rate)) {
            if (palm || pinch) pickDepth += guitar.string(0).displacement(pickProbe).down;
            if (pinch) thumbDepth = guitar.string(0).displacement(thumbProbe).down;
        }
        auto picked = strum ? vg::rightHand::stroke(time, openStroke)
                            : singlePick(time, .165, pickDepth);
        if (strum) LabStrum::followWires(picked, strumWires, wire.length);
        if (pinch) {
            picked.x = node - pinchOffset;
            const auto thumb = action == HandSound::pinch ? pulse(time, {.170, .008, .026, .008}).value : 0;
            motion.pickAt(picked, .0028 * thumb, {-.005 - pinchOffset, .004, -.001});
            picking = motion.right;
            if (thumb > 0) {
                auto& pad = *picking.fingers[0].tip;
                pad.x = node;
                pad.down += (thumbDepth - pickDepth + .00017) * thumb;
                pad.across = std::lerp(pad.across, 0., thumb);
            }
            motion.fret(std::array{fretFinger(time, pinchFret, 0, .017, .051)});
            fretting = motion.left;
        } else if (palm || action == HandSound::pick) {
            const auto pressure = move(time, .023, .098, -.025, action == HandSound::dead ? -.0204 : -.02218);
            picking.pose = {{.593, pressure.value, .020},
                            -std::numbers::pi * .5, 0, 0};
            const auto index = HandLab::point(picked) - vg::HandPoint{-.0055, .004, -.0055};
            picking.fingers[0].tip = index - vg::HandPoint{-.003, .002, .005};
            picking.fingers[1].tip = index;
            picking.grip = vg::PickGrip{HandLab::edgeOffset};
            picking.palmContact = palm;
        } else {
            motion.pickAt(picked);
            picking = motion.right;
        }

        if (action == HandSound::harmonic || action == HandSound::release) {
            const bool harmonic = action == HandSound::harmonic;
            const auto target = vg::leftHand::contact(time, {
                harmonic ? wire.length * .5 : fretCoordinate(5) - .0065,
                0, leftHome, harmonic ? -.00292 : fingerHeight(fretCoordinate(5) - .0065),
                {.075, .050}, vg::motion::Interval{harmonic ? .208 : .39, .035}});
            motion.fret(std::array{target});
            fretting = motion.left;
        }

        const auto results = hands.step(guitar, fretting, picking);
        audio.push_back(static_cast<float>(circuit.step(source.step(guitar), 0, {})));
        if (sample % (rate / 6000) == 0) {
            for (std::size_t s = 0; s < results.size(); ++s) {
                trace << time << ',' << (strum ? 6 - s : 3) << ',' << results[s].supportingFret << ','
                      << hands.normalLoad(guitar, s, true, vg::HandContact::pick) << ','
                      << hands.normalLoad(guitar, s, false, contact) << ','
                      << hands.normalLoad(guitar, s, true, vg::HandContact::palm) << ','
                      << hands.normalLoad(guitar, s, true, vg::HandContact::thumb) << ','
                      << results[s].contactConverged << '\n';
            }
        }
    }
    writeWave(file.string() + ".wav", audio, static_cast<std::uint32_t>(rate));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto option = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
        const bool funkOnly = option == "--funk";
        const bool deadOnly = option == "--dead-strum";
        const bool bassOnly = option == "--bass-cut";
        const bool sixStringTake = option == "--six-string-take";
        const bool longTake = option == "--long-six-string-take";
        const bool higherTake = option == "--higher-downstroke";
        const bool openStudy = option == "--open-study";
        const bool instrumentStudy = option == "--instrument-study";
        const bool instrumentTake = option == "--new-instrument-take";
        const bool teleTake = option == "--telecaster";
        const bool techniques = option == "--techniques";
        const bool fretPress = option == "--fret-press";
        const bool pickupStudy = option == "--strum-tone";
        const bool bend = option == "--bend";
        const bool mutedStroke = option == "--muted-stroke";
        const bool hands = option == "--hands";
        const bool handContacts = option == "--hand-contacts";
        const bool phrase = option == "--phrase" || option == "--phrase-fixed";
        const bool acceptsTail = longTake || higherTake || instrumentTake || teleTake;
        const int first = funkOnly || deadOnly || bassOnly || sixStringTake || longTake || higherTake ||
                          openStudy || instrumentStudy || instrumentTake || teleTake || techniques || fretPress ||
                          pickupStudy || bend || mutedStroke || hands || handContacts || phrase ? 2 : 1;
        if (argc <= first || argc > first + 3 + (fretPress ? 2 : static_cast<int>(acceptsTail || bend)) ||
            (fretPress && argc == first + 4)) {
            std::cerr << "Usage: guitar_lab [--funk|--dead-strum|--bass-cut|--six-string-take|"
                         "--long-six-string-take|--higher-downstroke|--open-study|--instrument-study|"
                         "--new-instrument-take|--telecaster|--techniques|--fret-press|--strum-tone|--bend|--muted-stroke|--hands|--hand-contacts|--phrase|--phrase-fixed] "
                         "OUTPUT_FOLDER [96000|192000] [MODES]\n"
                         "  Long takes also accept [TAIL_SECONDS]. --fret-press accepts [LANDING_MS HOLD_N].\n"
                         "  --bend also accepts [SEMITONES].\n";
            return 1;
        }
        const auto rate = argc > first + 1 ? std::stoi(argv[first + 1]) : 96000;
        const auto modes = argc > first + 2 ? std::stoi(argv[first + 2]) : 192;
        if ((rate != 96000 && rate != 192000) || modes < 16 || modes > 320)
            throw std::invalid_argument("Unsupported sample rate or mode budget");
        const std::filesystem::path output(argv[first]);
        std::filesystem::create_directories(output);
        if (phrase) {
            phraseTake(output, rate, modes, option == "--phrase");
            return 0;
        }
        if (handContacts) {
            for (const auto& [name, action] : {
                std::pair{"13-open-pick", HandSound::pick}, std::pair{"14-palm-mute", HandSound::palm},
                std::pair{"15-dead-note", HandSound::dead}, std::pair{"16-natural-harmonic", HandSound::harmonic},
                std::pair{"17-pinch-harmonic", HandSound::pinch}, std::pair{"18-fret-release", HandSound::release},
                std::pair{"19-fret-buzz", HandSound::buzz}, std::pair{"20-open-strum", HandSound::openStrum},
                std::pair{"21-pinch-reference", HandSound::pinchReference}})
                handSoundTake(output, name, action, rate, modes);
            return 0;
        }
        if (mutedStroke) {
            mutedStrokeTake(output, "01-muted-down", true, .140, rate, modes);
            mutedStrokeTake(output, "02-muted-up", false, .215, rate, modes);
            return 0;
        }
        if (bend) {
            if (argc == first + 4) {
                const auto semitones = std::stod(argv[first + 3]);
                if (!(semitones >= .5 && semitones <= 2))
                    throw std::invalid_argument("Bend accepts 0.5-2 semitones on the reference string");
                bendTake(output, "custom-bend", semitones, rate, modes);
            } else {
                bendTake(output, "01-half-step", 1, rate, modes);
                bendTake(output, "02-whole-step", 2, rate, modes);
                bendTake(output, "03-no-bend", 0, rate, modes);
            }
            return 0;
        }
        if (pickupStudy) {
            techniqueTake(output, "03-f-major-barre", Technique::barre, rate, modes, true);
            return 0;
        }
        if (fretPress) {
            if (argc == first + 5) {
                const auto landingMs = std::stod(argv[first + 3]);
                const auto hold = std::stod(argv[first + 4]);
                if (!(landingMs >= 12 && landingMs <= 180 && hold >= .25 && hold <= 7))
                    throw std::invalid_argument("Fret press accepts 12-180 ms and 0.25-7 N");
                fretPressTake(output, "custom-press", {landingMs / 1000, hold}, rate, modes);
            } else {
                fretPressTake(output, "01-fast-light", {.016, 3.2}, rate, modes);
                fretPressTake(output, "02-soft-light", {.095, 3.2}, rate, modes);
                fretPressTake(output, "03-soft-firm", {.095, 5.4}, rate, modes);
                fretPressTake(output, "04-soft-too-light", {.095, .40}, rate, modes);
            }
            return 0;
        }
        if (techniques || hands) {
            for (const auto& [name, action] : {
                std::pair{"01-hammer-on", Technique::hammer},
                std::pair{"02-pull-off", Technique::pull},
                std::pair{"03-f-major-barre", Technique::barre},
                std::pair{"04-slide-up", Technique::slideUp},
                std::pair{"05-finger-pluck", Technique::finger},
                std::pair{"06-left-hand-tap", Technique::leftTap},
                std::pair{"07-right-hand-tap", Technique::rightTap},
                std::pair{"08-slide-down", Technique::slideDown}})
                techniqueTake(output, name, action, rate, modes, false, hands);
            if (hands) {
                mutedStrokeTake(output, "09-muted-down", true, .140, rate, modes, true);
                mutedStrokeTake(output, "10-muted-up", false, .215, rate, modes, true);
                fretPressTake(output, "11-fret-press", {.095, 3.2}, rate, modes, true);
                bendTake(output, "12-bend", 2, rate, modes, true);
            }
            return 0;
        }
        if (instrumentStudy) {
            for (const auto& [name, revision] : {
                std::pair{"01-pickup-only", GuitarRevision::pickup},
                std::pair{"02-wire-only", GuitarRevision::wires},
                std::pair{"03-combined", GuitarRevision::instrument}}) {
                funk(output, rate, modes, {name, "xxo", 3, PadProfile::yielding, 0, 5,
                                          .58, 1.75, true, -.00030, .16, .0195, revision});
            }
            simulate(output, {"04-point-fret-press", Gesture::press}, rate, modes);
            simulate(output, {"05-crowned-fret-press", Gesture::press}, rate, modes, true);
            simulate(output, {"06-point-fret-buzz", Gesture::buzz}, rate, modes);
            simulate(output, {"07-crowned-fret-buzz", Gesture::buzz}, rate, modes, true);
            return 0;
        }
        if (openStudy) {
            strum(output, rate, modes, Sweep::full);
            strum(output, rate, modes, Sweep::even, "even-level", 0);
            strum(output, rate, modes, Sweep::even, "even-deeper-treble", .00020);
            strum(output, rate, modes, Sweep::even, "even-shallower-treble", -.00020);
            strum(output, rate, modes, Sweep::even, "even-lighter-treble", -.00030);
            return 0;
        }
        if (acceptsTail) {
            const auto name = teleTake ? "telecaster-contacts" :
                              instrumentTake ? "six-string-new-instrument" :
                              higherTake ? "six-string-higher-downstroke" : "six-string-cut-cut-open-long";
            const auto tail = argc > first + 3 ? std::stod(argv[first + 3]) : 1.75;
            if (!std::isfinite(tail) || tail < 0 || tail > 120)
                throw std::invalid_argument("Tail length must be between 0 and 120 seconds");
            funk(output, rate, modes, {name, "xxo", 3, PadProfile::yielding,
                                      0, 5, .58, tail, true, -.00030, .16,
                                      higherTake || instrumentTake || teleTake ? .0195 : 0,
                                      instrumentTake || teleTake ? GuitarRevision::instrument
                                                                 : GuitarRevision::reference,
                                      teleTake});
            return 0;
        }
        if (sixStringTake) {
            funk(output, rate, modes, {"six-string-cut-cut-open", "xxo", 3, PadProfile::yielding, 0, 5});
            return 0;
        }
        if (bassOnly) {
            funk(output, rate, modes, {"01-mid-wide", "xx", 3, PadProfile::wide});
            funk(output, rate, modes, {"02-bass-wide", "xx", 3, PadProfile::wide, 0, 2});
            funk(output, rate, modes, {"03-bass-yielding", "xx", 3, PadProfile::yielding, 0, 2});
            funk(output, rate, modes, {"04-full-yielding", "xx", 3, PadProfile::yielding, 0, 5});
            funk(output, rate, modes, {"05-bass-rhythm", "xxxx-x-xxx-xx-xx", 3, PadProfile::yielding, 0, 2});
            return 0;
        }
        if (deadOnly) {
            funk(output, rate, modes, {"01-point-contact", "xx", 3});
            funk(output, rate, modes, {"02-wide-pad-contact", "xx", 3, PadProfile::wide});
            funk(output, rate, modes, {"03-dead-strum-only", "xxxx-x-xxx-xx-xx", 3, PadProfile::wide});
            return 0;
        }
        if (funkOnly) {
            funk(output, rate, modes, {"01-fast-open", "xx", 0});
            funk(output, rate, modes, {"02-fast-one-finger", "xx", 1});
            funk(output, rate, modes, {"03-fast-three-fingers", "xx", 3});
            funk(output, rate, modes, {"04-funk-phrase", "axx-a-xax-xa-xxa", 3});
            return 0;
        }
        for (const auto scenario : scenarios) simulate(output, scenario, rate, modes);
        strum(output, rate, modes, Sweep::full);
        strum(output, rate, modes, Sweep::partial);
        strum(output, rate, modes, Sweep::muted);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
