#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace vg {

// Transverse coordinates in metres. Positive down is toward the fret crowns.
struct Vec2 {
    double down = 0;
    double across = 0;

    Vec2 operator+(Vec2 other) const { return {down + other.down, across + other.across}; }
    Vec2 operator-(Vec2 other) const { return {down - other.down, across - other.across}; }
    Vec2 operator*(double scale) const { return {down * scale, across * scale}; }
    Vec2& operator+=(Vec2 other) { return *this = *this + other; }
    double dot(Vec2 other) const { return down * other.down + across * other.across; }
};

struct StringSpec {
    double length = .648;
    double linearDensity = .0062;
    double openFrequency = 82.406889;
    double bendingRigidity = .00048;
    double axialRigidity = 39000;
    double lowDecay = .48;
    double highDecay = 9;
    double outerRadius = 0;
    double magneticAreaScale = 1;
    double windingPitch = 0;
};

struct ContactMaterial {
    double stiffness;
    double damping;
    double friction;
    double tangentialResistance = 0;
    bool dissipateOnRebound = false;
};

struct Fret {
    double x;
    double clearance;
    ContactMaterial material;
    double crownRadius = 0;
    double crownHalfWidth = 0;
};

struct ToolSpec {
    double radius;
    double mass;
    double gripStiffness;
    double gripDamping;
    ContactMaterial material;
    double acrossHalfLength = 0;
    double edgeHalfLength = 0;
    double axialHalfLength = 0;
    bool includeWireRadius = false;
    // Half-angle in radians of the bevel in the down/across plane. Zero uses a capsule.
    double edgeBevelHalfAngle = 0;
    bool resolveWindingSurface = false;
};

struct ContactStrip {
    // Half of a straight contact segment, relative to the tool centre.
    double halfLengthX;
    Vec2 halfSpan;
};

struct ToolTarget {
    double x;
    Vec2 position;
    Vec2 velocity;
    double edgeAngle = 0;
    double edgeAngularVelocity = 0;
    double axialVelocity = 0;
    std::optional<ContactStrip> strip{};
};

struct Tool {
    ToolSpec spec;
    Vec2 position;
    Vec2 velocity{};
    Vec2 stringReaction{};
};

struct StepResult {
    double bridgeForce = 0;
    double stringEnergy = 0;
    double stringWork = 0;
    double stringLoss = 0;
    double midpointResidual = 0;
    double maximumContact = 0;
    int supportingFret = -1;
    int touchingFrets = 0;
    bool contactConverged = true;
    double instantaneousTension = 0;
    double stringContactLoad = 0;
};

class Guitar;

// An entire fixed-length stiff string. Frets and driven tools supply forces at
// interior ports. All ports use the same power-conjugate modal interpolation.
class String {
public:
    String(StringSpec spec, double sampleRate, std::size_t modes, std::vector<Fret> frets = {});

    StepResult step(std::span<Tool> tools = {}, std::span<const ToolTarget> targets = {});
    Vec2 displacement(double x) const;
    std::vector<double> prepareDisplacementTap(double x) const;
    Vec2 displacement(std::span<const double> weights) const;
    Vec2 velocity(double x) const;
    Vec2 averageVelocity(double x, double width) const;
    double toolNormalLoad(std::size_t tool) const;
    double modalFrequency(std::size_t order) const;
    double tension() const { return tension_; }
    double outerRadius() const { return spec_.outerRadius; }
    double magneticAreaScale() const { return spec_.magneticAreaScale; }
    double energy() const;

    // Used by the numerical reference tests.
    void exciteMode(std::size_t order, Vec2 displacement, Vec2 velocity = {});

    static std::vector<Fret> frets(double length, int count, double nutClearance,
                                   double saddleClearance, double relief, ContactMaterial material);

private:
    friend class Guitar;
    struct Mode {
        Vec2 displacement{};
        Vec2 velocity{};
        Vec2 midpoint{};
        Vec2 stretchForce{};
        double omegaSquared;
        double decay;
        double mobility;
        double fretSlope;
        double bendingForceWeight;
        double strainWeight;
    };
    struct ToolStep {
        Vec2 midpoint;
        double mobility;
    };
    struct FretPort {
        double x;
        double clearance;
        ContactMaterial material;
        double mobility = 0;
        int fret;
    };
    struct Contact {
        std::size_t basis;
        int fret = -1;
        int tool = -1;
        Vec2 normal;
        double overlap;
        ContactMaterial material;
        double stringMobility;
        Vec2 force{};
        Vec2 surfaceVelocity{};
    };

    StringSpec spec_;
    double step_;
    double modalMass_;
    double tension_;
    double startStrain_ = 0;
    double nearestFretClearance_ = 0;
    std::vector<Mode> modes_;
    std::vector<FretPort> fretPorts_;
    std::vector<double> fretBasis_;
    std::vector<double> toolBasis_;
    std::vector<double> toolPositions_;
    std::vector<double> toolMobilities_;
    std::vector<ToolStep> toolSteps_;
    std::vector<Contact> contacts_;

    void makeBasis(double x, std::span<double> output) const;
    std::span<const double> basis(const Contact& contact) const;
    Vec2 sum(std::span<const double> weights, Vec2 Mode::*field) const;
    double mobility(std::span<const double> weights) const;
    double strain(double advance) const;
    double solveStretch();
    static void predictTools(double step, std::span<Tool> tools, std::span<const ToolTarget> targets,
                             std::vector<ToolStep>& states);
    static void advanceTools(double step, std::span<Tool> tools, std::span<const ToolStep> states);
    void predict(std::span<const Tool> tools, std::span<const ToolTarget> targets,
                 std::span<const ToolStep> states, Vec2 origin, double acrossSlope = 0);
    double solveContactSweep(std::span<ToolStep> states);
    StepResult finish(std::span<Tool> tools, bool converged);
};

struct StringSetup {
    StringSpec wire;
    Vec2 origin;
    std::vector<Fret> frets;
    double contactRadius = 0;
    double acrossSlope = 0;
};

// One driven tool has one state across all strings. A force from any string
// changes the tool velocity seen by the other strings in the same solve.
class Guitar {
public:
    Guitar(double sampleRate, std::size_t modes, std::vector<StringSetup> strings);
    std::span<const StepResult> step(std::span<Tool> tools, std::span<const ToolTarget> targets);
    const String& string(std::size_t index) const { return strings_.at(index); }
    std::size_t stringCount() const { return strings_.size(); }
    double stepSeconds() const { return step_; }
    Vec2 stringOrigin(std::size_t index, double x = 0) const;
    double wireContactLoad(std::size_t first, std::size_t second) const;

private:
    struct WireSite {
        std::vector<double> firstBasis, secondBasis;
        double mobility;
        Vec2 restSeparation;
    };
    struct WirePair {
        std::size_t first, second;
        double radii;
        double restAcrossGap;
        std::vector<WireSite> sites;
    };
    struct WireContact {
        const WirePair* pair;
        const WireSite* site;
        Vec2 normal;
        double overlap;
        double load = 0;
    };
    double step_;
    std::vector<String> strings_;
    std::vector<Vec2> origins_;
    std::vector<double> acrossSlopes_;
    std::vector<String::ToolStep> toolSteps_;
    std::vector<StepResult> results_;
    std::vector<WirePair> wirePairs_;
    std::vector<WireContact> wireContacts_;
    std::vector<double> acrossBounds_, speedBounds_;

    void predictWireContacts();
    double solveWireContacts();
};

}  // namespace vg
