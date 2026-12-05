// Offline observations for the performance trainer. No audio effects or MIDI muting.
#define main guitarLabEntry
#include "../lab/main.cpp"
#undef main

namespace {

struct Trial {
    int anchor = 0, first = 0, last = 5, direction = 1, pads = 0;
    double depth = 0, duration = 0, angle = 0, padDown = 0, padOffset = 0, padPitch = 0;
    double releaseLead = 0, releaseTime = 0;
};

struct WireObservation {
    double at = -1, peak = 0, early = 0, late = 0;
    int loadedPads = 0, fretSamples = 0;
};

void simulate(const Trial& trial, int rate, std::size_t modes) {
    vg::Guitar guitar(rate, modes, sixStrings(true, GuitarRevision::instrument));
    const auto lower = trial.first * spacing - .0042;
    const auto upper = trial.last * spacing + .0042;
    const auto center = .5 * (trial.first + trial.last) * spacing;
    const auto halfSpan = .5 * (trial.last - trial.first) * spacing + .0015;
    const auto anchor = fretCoordinate(trial.anchor) - .007 + trial.padOffset;
    constexpr double onset = .070, pickHome = -.0032;
    const bool down = trial.direction > 0;
    const vg::rightHand::Stroke stroke{.539, down ? lower : upper, down ? upper : lower,
        pickHome, trial.depth, {onset, trial.duration},
        {onset - .019, .017, trial.duration + .006, .013}, {}, {}, trial.angle, trial.angle};
    constexpr vg::ToolSpec bevel{.00024, .00024, 1300, .55, {1.1e6, 4.5, .23}, 0, .00023};
    std::array<vg::Tool, vg::fingerCount> tools{};
    tools[0] = {bevel, {pickHome, stroke.fromAcross}};
    for (std::size_t i = 1; i < tools.size(); ++i)
        tools[i] = {mutePad(PadProfile::yielding, halfSpan, i == 1), {leftHome, center}};
    HandLab hand(tools);
    std::array<vg::ToolTarget, vg::fingerCount - 1> targets{};
    constexpr std::array side{true, true, true, true};
    std::array<WireObservation, 6> observations{};
    int failures = 0;
    const auto frames = static_cast<int>((onset + trial.duration + .084) * rate);
    for (int frame = 0; frame < frames; ++frame) {
        const auto time = static_cast<double>(frame) / rate;
        for (int i = 0; i < trial.pads; ++i) {
            const auto x = anchor + trial.padPitch * i;
            // Release from the local fretting height. The simulator decides
            // whether each pad stays touching and whether a fret still supports.
            const auto press = std::clamp(fingerHeight(x) + .00046, trial.padDown, -.0007);
            const auto land = move(time, {0, .026}, leftHome, press).value;
            const auto release = move(time, {onset - trial.releaseLead, trial.releaseTime}, 0,
                                      trial.padDown - press).value;
            targets[i] = {x, {land + release, center}};
        }
        hand.fret(targets, side);
        hand.pickAt(vg::rightHand::stroke(time, stroke));
        const auto result = hand.step(guitar);
        failures += !result.front().contactConverged;
        for (std::size_t s = 0; s < observations.size(); ++s) {
            auto& observation = observations[s];
            const auto load = hand.load(guitar, s, 0);
            observation.peak = std::max(observation.peak, load);
            if (observation.at < 0 && load >= .003) {
                observation.at = time;
                for (int i = 1; i <= trial.pads; ++i)
                    observation.loadedPads += hand.load(guitar, s, i) >= .008;
            }
            if (observation.at < 0) continue;
            const auto age = time - observation.at;
            if (age < .024) {
                observation.early += result[s].stringEnergy;
                observation.fretSamples += result[s].supportingFret >= 0;
            } else if (age >= .050 && age < .074) {
                observation.late += result[s].stringEnergy;
            }
        }
    }
    std::cout << failures;
    for (const auto& o : observations) {
        std::cout << ',' << o.at << ',' << o.peak << ',' << o.loadedPads << ','
                  << o.early / rate << ',' << o.late / rate << ','
                  << o.fretSamples / (.024 * rate);
    }
    std::cout << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int rate = std::stoi(argv[1]);
    const auto modes = std::stoul(argv[2]);
    std::cout.precision(10);
    Trial trial;
    while (std::cin >> trial.anchor >> trial.first >> trial.last >> trial.direction >> trial.pads
           >> trial.depth >> trial.duration >> trial.angle >> trial.padDown >> trial.padOffset
           >> trial.padPitch >> trial.releaseLead >> trial.releaseTime) {
        simulate(trial, rate, modes);
    }
    return std::cin.eof() ? 0 : 2;
}
