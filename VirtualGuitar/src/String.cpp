#include "vg/String.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace vg {
namespace {

constexpr double pi = std::numbers::pi;
constexpr double contactMargin = .00010;
constexpr double forceTolerance = 2.e-5;
constexpr int contactSweeps = 320;
constexpr std::array padNodes{-.7745966692, 0., .7745966692};
constexpr std::array padWeights{5. / 18., 4. / 9., 5. / 18.};

struct Surface {
    Vec2 normal;
    double overlap;
    Vec2 velocity;
    double normalCurvature = 0;
};

double magnitude(Vec2 vector) {
    return std::hypot(vector.down, vector.across);
}

Surface beveledEdge(Vec2 position, Vec2 axis, const ToolSpec& spec, double wireRadius,
                    double angularVelocity) {
    const Vec2 lateral{-axis.across, axis.down};
    const auto tip = axis * spec.edgeHalfLength;
    const auto halfWidth = 2 * spec.edgeHalfLength * std::tan(spec.edgeBevelHalfAngle);
    const std::array corners{tip, tip * -1 + lateral * halfWidth, tip * -1 - lateral * halfWidth};
    double nearestSquared = std::numeric_limits<double>::infinity();
    Vec2 nearest, outward;
    bool inside = true;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto a = corners[i];
        const auto edge = corners[(i + 1) % corners.size()] - a;
        const Vec2 edgeNormal{edge.across, -edge.down};
        const auto relative = position - a;
        inside = inside && relative.dot(edgeNormal) <= 0;
        const auto closest = a + edge * std::clamp(relative.dot(edge) / edge.dot(edge), 0., 1.);
        const auto offset = position - closest;
        const auto squared = offset.dot(offset);
        if (squared < nearestSquared) {
            nearestSquared = squared;
            nearest = closest;
            outward = edgeNormal * (1 / magnitude(edgeNormal));
        }
    }
    const auto distance = std::sqrt(nearestSquared);
    const auto signedDistance = inside ? -distance : distance;
    const auto normal = distance > 1.e-12 ? (position - nearest) * (1 / signedDistance) : outward;
    const auto contactPoint = nearest + normal * spec.radius;
    const Vec2 velocity{-contactPoint.across * angularVelocity, contactPoint.down * angularVelocity};
    return {normal, spec.radius + wireRadius - signedDistance, velocity};
}

Surface contactSurface(Vec2 separation, const ToolSpec& spec, const ToolTarget& target, double wireRadius) {
    const auto combinedRadius = spec.radius + wireRadius;
    if (spec.edgeHalfLength == 0) {
        auto halfSpan = target.strip ? target.strip->halfSpan : Vec2{0, spec.acrossHalfLength};
        const auto lengthSquared = halfSpan.dot(halfSpan);
        if (lengthSquared > 0)
            separation = separation - halfSpan * std::clamp(separation.dot(halfSpan) / lengthSquared, -1., 1.);
        const auto distance = magnitude(separation);
        const auto normal = distance > 1.e-12 ? separation * (1 / distance) : Vec2{1, 0};
        return {normal, combinedRadius - distance, {}};
    }
    const Vec2 axis{std::cos(target.edgeAngle), std::sin(target.edgeAngle)};
    if (spec.edgeBevelHalfAngle > 0)
        return beveledEdge(separation, axis, spec, wireRadius, target.edgeAngularVelocity);
    const auto projected = separation.dot(axis);
    const auto along = std::clamp(projected, -spec.edgeHalfLength, spec.edgeHalfLength);
    const auto offset = separation - axis * along;
    const auto distance = magnitude(offset);
    const auto normal = distance > 1.e-12 ? offset * (1 / distance) : Vec2{-axis.across, axis.down};
    const auto contactPoint = axis * along + normal * spec.radius;
    const Vec2 edgeVelocity{-contactPoint.across, contactPoint.down};
    const auto curvature = along != projected && distance > spec.radius * .5 ? 1 / distance : 0;
    return {normal, combinedRadius - distance, edgeVelocity * target.edgeAngularVelocity, curvature};
}

double applyWindingSurface(Surface& surface, double x, double pitch, const ToolSpec& spec,
                           const ToolTarget& target) {
    // Rounded turns and a rounded pick span the groove between adjacent turns.
    // Smooth the intervening sag as the load transfers from one turn to the next.
    const auto halfPitch = .5 * pitch;
    const auto radius = halfPitch + spec.radius;
    const auto sag = halfPitch * halfPitch / (radius + std::sqrt(radius * radius - halfPitch * halfPitch));
    const auto azimuth = std::atan2(-surface.normal.across, -surface.normal.down);
    const auto phase = 2 * pi * x / pitch - azimuth;
    const auto slope = .5 * sag * std::sin(phase);
    const Vec2 tangent{-surface.normal.across, surface.normal.down};
    const auto gradient = surface.normal - tangent * (slope * surface.normalCurvature);
    const auto scale = magnitude(gradient);
    const auto faceRotation = surface.normalCurvature == 0 ? target.edgeAngularVelocity : 0;
    const auto closingSpeed = slope * (faceRotation - 2 * pi * target.axialVelocity / pitch) / scale;
    surface.normal = gradient * (1 / scale);
    surface.overlap = (surface.overlap - .5 * sag * (1 - std::cos(phase))) / scale;
    surface.velocity += surface.normal * closingSpeed;
    // Keep the Hertz force and damping referenced to the unscaled overlap.
    return scale * scale * std::sqrt(scale);
}

double potential(double overlap, double stiffness) {
    const auto positive = std::max(0.0, overlap);
    return .4 * stiffness * positive * positive * std::sqrt(positive);
}

double pressure(double first, double last, double step, ContactMaterial material) {
    if (first <= 0 && last <= 0) return 0;
    const auto change = last - first;
    const auto middle = std::max(0.0, .5 * (first + last));
    const auto elastic = std::abs(change) > 1.e-12
        ? (potential(last, material.stiffness) - potential(first, material.stiffness)) / change
        : material.stiffness * middle * std::sqrt(middle);
    const auto compressionSpeed = change / step;
    const auto loss = material.damping * std::sqrt(middle)
                    * (material.dissipateOnRebound ? compressionSpeed : std::max(0.0, compressionSpeed));
    return std::max(0.0, elastic + loss);
}

double contactLoad(double overlap, double approach, double mobility, double step, ContactMaterial material) {
    double low = 0;
    double high = pressure(overlap, overlap + step * approach, step, material);
    if (high == 0) return 0;
    for (int iteration = 0; iteration < 29; ++iteration) {
        const auto trial = .5 * (low + high);
        const auto nextOverlap = overlap + step * (approach - mobility * trial);
        if (trial < pressure(overlap, nextOverlap, step, material)) low = trial;
        else high = trial;
    }
    return .5 * (low + high);
}

}  // namespace

String::String(StringSpec spec, double sampleRate, std::size_t modes, std::vector<Fret> frets)
    : spec_(spec), step_(1 / sampleRate), modalMass_(spec.linearDensity * spec.length * .5),
      tension_(spec.linearDensity * std::pow(2 * spec.length * spec.openFrequency, 2)
               - spec.bendingRigidity * std::pow(pi / spec.length, 2)) {
    if (spec.length <= 0 || spec.linearDensity <= 0 || spec.openFrequency <= 0 ||
        spec.bendingRigidity < 0 || spec.axialRigidity < 0 || spec.lowDecay < 0 || spec.highDecay < 0 ||
        !(spec.outerRadius >= 0 && std::isfinite(spec.outerRadius)) ||
        !(spec.magneticAreaScale >= 0 && std::isfinite(spec.magneticAreaScale)) ||
        !(spec.windingPitch >= 0 && spec.windingPitch <= 2 * spec.outerRadius) ||
        sampleRate <= 0 || tension_ <= 0 || modes == 0) {
        throw std::invalid_argument("Invalid string or numerical configuration");
    }
    const auto half = .5 * step_;
    modes_.reserve(modes);
    for (std::size_t order = 1; order <= modes; ++order) {
        const auto k = order * pi / spec_.length;
        const auto omegaSquared = k * k * (tension_ + spec_.bendingRigidity * k * k) / spec_.linearDensity;
        const auto frequency = std::sqrt(omegaSquared) / (2 * pi);
        // A fixed physical bandwidth keeps mode selection independent of the
        // integration sample rate used for convergence checks.
        if (frequency > 19000 && order > 1) break;
        const auto decay = 2 * (spec_.lowDecay + spec_.highDecay * std::pow(frequency / 8000, 2));
        const auto denominator = 1 + half * decay + half * half * omegaSquared;
        const auto slope = k * std::cos(order * pi);
        modes_.push_back({{}, {}, {}, {}, omegaSquared, decay, half / (modalMass_ * denominator),
                          slope, spec_.bendingRigidity * k * k * slope, .5 * spec_.length * k * k});
    }
    fretPorts_.reserve(frets.size() * padNodes.size());
    for (std::size_t i = 0; i < frets.size(); ++i) {
        const auto& fret = frets[i];
        if (fret.x - fret.crownHalfWidth <= 0 || fret.x + fret.crownHalfWidth >= spec.length ||
            fret.clearance < 0 || fret.crownRadius < 0 || fret.crownHalfWidth < 0 ||
            fret.crownHalfWidth > fret.crownRadius)
            throw std::invalid_argument("Invalid fret geometry");
        if (fret.crownHalfWidth == 0) {
            fretPorts_.push_back({fret.x, fret.clearance, fret.material, 0, static_cast<int>(i)});
            continue;
        }
        for (std::size_t sample = 0; sample < padNodes.size(); ++sample) {
            const auto offset = padNodes[sample] * fret.crownHalfWidth;
            const auto sag = offset * offset / (fret.crownRadius +
                std::sqrt(fret.crownRadius * fret.crownRadius - offset * offset));
            auto material = fret.material;
            material.stiffness *= padWeights[sample];
            material.damping *= padWeights[sample];
            fretPorts_.push_back({fret.x + offset, fret.clearance + sag, material, 0, static_cast<int>(i)});
        }
    }
    nearestFretClearance_ = std::numeric_limits<double>::infinity();
    fretBasis_.resize(fretPorts_.size() * modes_.size());
    for (std::size_t i = 0; i < fretPorts_.size(); ++i) {
        auto weights = std::span(fretBasis_).subspan(i * modes_.size(), modes_.size());
        makeBasis(fretPorts_[i].x, weights);
        fretPorts_[i].mobility = mobility(weights);
        nearestFretClearance_ = std::min(nearestFretClearance_, fretPorts_[i].clearance);
    }
    contacts_.reserve(fretPorts_.size() + 8 * padNodes.size());
    toolBasis_.reserve(8 * padNodes.size() * modes_.size());
    toolPositions_.reserve(8 * padNodes.size());
    toolMobilities_.reserve(8 * padNodes.size());
    toolSteps_.reserve(8);
}

std::vector<Fret> String::frets(double length, int count, double nutClearance, double saddleClearance,
                               double relief, ContactMaterial material) {
    std::vector<Fret> result;
    for (int i = 1; i <= count; ++i) {
        const auto fraction = 1 - std::exp2(-i / 12.0);
        const auto clearance = std::lerp(nutClearance, saddleClearance, fraction)
                             + relief * std::sin(pi * fraction);
        result.push_back({length * fraction, clearance, material});
    }
    return result;
}

void String::makeBasis(double x, std::span<double> output) const {
    const auto angle = pi * std::clamp(x, 0.0, spec_.length) / spec_.length;
    for (std::size_t i = 0; i < output.size(); ++i) output[i] = std::sin((i + 1) * angle);
}

std::span<const double> String::basis(const Contact& contact) const {
    const auto& weights = contact.tool < 0 ? fretBasis_ : toolBasis_;
    return std::span(weights).subspan(contact.basis, modes_.size());
}

Vec2 String::sum(std::span<const double> weights, Vec2 Mode::*field) const {
    Vec2 result;
    for (std::size_t i = 0; i < modes_.size(); ++i) result += (modes_[i].*field) * weights[i];
    return result;
}

double String::mobility(std::span<const double> weights) const {
    double result = 0;
    for (std::size_t i = 0; i < modes_.size(); ++i) result += modes_[i].mobility * weights[i] * weights[i];
    return result;
}

double String::strain(double advance) const {
    double result = 0;
    for (const auto& mode : modes_) {
        const auto displacement = mode.displacement + mode.midpoint * advance;
        result += mode.strainWeight * displacement.dot(displacement);
    }
    return result;
}

double String::solveStretch() {
    if (spec_.axialRigidity == 0) return 0;
    // Discrete derivative of EA/(8L) * integral(|u_x|^2)^2.
    const auto extraTension = spec_.axialRigidity * (startStrain_ + strain(step_)) / (4 * spec_.length);
    double change = 0;
    for (auto& mode : modes_) {
        const auto stiffness = extraTension * mode.strainWeight;
        const auto free = mode.midpoint - mode.stretchForce * mode.mobility;
        mode.midpoint = (free - mode.displacement * (stiffness * mode.mobility))
                      * (1 / (1 + stiffness * mode.mobility * .5 * step_));
        const auto force = (mode.displacement + mode.midpoint * (.5 * step_)) * -stiffness;
        change = std::max(change, magnitude(force - mode.stretchForce));
        mode.stretchForce = force;
    }
    return change;
}

double String::solveContactSweep(std::span<ToolStep> states) {
    auto change = solveStretch();
    for (auto& contact : contacts_) {
        const auto weights = basis(contact);
        auto* tool = contact.tool < 0 ? nullptr : &states[contact.tool];
        const auto combined = contact.stringMobility + (tool ? tool->mobility : 0);
        const auto relative = (tool ? tool->midpoint : Vec2{}) + contact.surfaceVelocity - sum(weights, &Mode::midpoint)
                            + contact.force * combined;
        const auto normal = contact.normal;
        const auto tangent = Vec2{-normal.across, normal.down};
        const auto normalLoad = contactLoad(contact.overlap, relative.dot(normal), combined,
                                            step_, contact.material);
        const auto frictionLimit = contact.material.friction * normalLoad;
        const auto shear = contact.material.tangentialResistance;
        const auto compliance = shear > 0 ? combined + 1 / shear : combined;
        const auto tangentialLoad = std::clamp(relative.dot(tangent) / compliance, -frictionLimit, frictionLimit);
        const auto force = normal * normalLoad + tangent * tangentialLoad;
        const auto correction = force - contact.force;
        contact.force = force;
        change = std::max(change, magnitude(correction));
        for (std::size_t i = 0; i < modes_.size(); ++i)
            modes_[i].midpoint += correction * (weights[i] * modes_[i].mobility);
        if (tool) tool->midpoint += correction * (-tool->mobility);
    }
    return change;
}

void String::predictTools(double step, std::span<Tool> tools, std::span<const ToolTarget> targets,
                          std::vector<ToolStep>& states) {
    if (tools.size() != targets.size()) throw std::invalid_argument("Each tool needs a target");
    const auto half = .5 * step;
    states.resize(tools.size());
    for (std::size_t i = 0; i < tools.size(); ++i) {
        auto& tool = tools[i];
        const auto& target = targets[i];
        if (tool.spec.radius <= 0 || tool.spec.acrossHalfLength < 0 ||
            tool.spec.edgeHalfLength < 0 || tool.spec.axialHalfLength < 0 || tool.spec.mass <= 0 ||
            !(tool.spec.edgeBevelHalfAngle >= 0 && tool.spec.edgeBevelHalfAngle < pi / 2) ||
            (tool.spec.edgeBevelHalfAngle > 0 && tool.spec.edgeHalfLength == 0) ||
            tool.spec.gripStiffness < 0 ||
            tool.spec.gripDamping < 0 || !std::isfinite(target.x))
            throw std::invalid_argument("Invalid tool or contact position");
        const auto spring = tool.spec.gripStiffness;
        const auto loss = tool.spec.gripDamping;
        const auto denominator = 1 + half * (loss + half * spring) / tool.spec.mass;
        auto& state = states[i];
        state.mobility = half / (tool.spec.mass * denominator);
        state.midpoint = tool.velocity * (1 / denominator)
                       + ((target.position - tool.position) * spring + target.velocity * loss) * state.mobility;
        tool.stringReaction = {};
    }
}

void String::advanceTools(double step, std::span<Tool> tools, std::span<const ToolStep> states) {
    for (std::size_t i = 0; i < tools.size(); ++i) {
        tools[i].position += states[i].midpoint * step;
        tools[i].velocity = states[i].midpoint * 2 - tools[i].velocity;
    }
}

void String::predict(std::span<const Tool> tools, std::span<const ToolTarget> targets,
                     std::span<const ToolStep> states, Vec2 origin, double acrossSlope) {
    const auto half = .5 * step_;
    startStrain_ = spec_.axialRigidity > 0 ? strain(0) : 0;
    double currentBound = 0;
    double predictedBound = 0;
    for (auto& mode : modes_) {
        mode.midpoint = (mode.velocity - mode.displacement * (half * mode.omegaSquared))
                      * (mode.mobility * modalMass_ / half);
        mode.stretchForce = {};
        currentBound += std::abs(mode.displacement.down);
        predictedBound += std::abs(mode.displacement.down + step_ * mode.midpoint.down);
    }
    contacts_.clear();
    // Each sine basis value is bounded by one, so quiet motion can skip the
    // crown quadrature once the whole string is clear of the closest fret.
    if (std::max(currentBound, predictedBound) >= nearestFretClearance_ - contactMargin) {
        for (std::size_t i = 0; i < fretPorts_.size(); ++i) {
            const auto offset = i * modes_.size();
            const auto weights = std::span(fretBasis_).subspan(offset, modes_.size());
            const auto& fret = fretPorts_[i];
            const auto overlap = sum(weights, &Mode::displacement).down - fret.clearance;
            const auto predicted = overlap + step_ * sum(weights, &Mode::midpoint).down;
            if (std::max(overlap, predicted) >= -contactMargin)
                contacts_.push_back({offset, fret.fret, -1, {-1, 0}, overlap,
                                     fret.material, fret.mobility, {}});
        }
    }
    const auto ports = tools.size() * padNodes.size();
    toolBasis_.resize(ports * modes_.size());
    toolPositions_.resize(ports, -1);
    toolMobilities_.resize(ports);
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const auto& tool = tools[i];
        const auto& target = targets[i];
        const auto stripReach = target.strip ? std::abs(target.strip->halfLengthX) : 0.;
        if (target.x + tool.spec.axialHalfLength + stripReach <= 0) continue;
        double contactX = target.x;
        if (target.strip && std::abs(target.strip->halfSpan.across) > 1.e-6) {
            const auto nominalAcross = origin.across + acrossSlope * target.x - tool.position.across;
            const auto fraction = std::clamp(nominalAcross / target.strip->halfSpan.across, -1., 1.);
            contactX += fraction * target.strip->halfLengthX;
        }
        const auto distributed = tool.spec.axialHalfLength > 0;
        const auto sampleCount = distributed ? padNodes.size() : 1;
        for (std::size_t sample = 0; sample < sampleCount; ++sample) {
            const auto x = contactX + (distributed ? padNodes[sample] * tool.spec.axialHalfLength : 0);
            if (x <= 0 || x >= spec_.length) continue;
            const auto port = i * padNodes.size() + sample;
            const auto offset = port * modes_.size();
            auto weights = std::span(toolBasis_).subspan(offset, modes_.size());
            if (toolPositions_[port] != x) {
                makeBasis(x, weights);
                toolPositions_[port] = x;
                toolMobilities_[port] = mobility(weights);
            }
            auto separation = sum(weights, &Mode::displacement) + origin - tool.position;
            separation.across += acrossSlope * x;
            const auto longitudinalShape = distributed ? padNodes[sample] * padNodes[sample] : 0;
            // The outer part of the finger pad sits a little farther from the string.
            separation.down += longitudinalShape * .00013;
            const auto wireRadius = tool.spec.includeWireRadius ? spec_.outerRadius : 0;
            auto surface = contactSurface(separation, tool.spec, target, wireRadius);
            const auto winding = tool.spec.resolveWindingSurface && wireRadius > 0 && spec_.windingPitch > 0 &&
                                 tool.spec.edgeHalfLength > 0 && tool.spec.edgeBevelHalfAngle == 0;
            const auto materialScale = winding ? applyWindingSurface(surface, x, spec_.windingPitch, tool.spec, target) : 1.;
            if (target.axialVelocity != 0) {
                Vec2 slope;
                const auto waveNumber = std::numbers::pi / spec_.length;
                for (std::size_t mode = 0; mode < modes_.size(); ++mode) {
                    const auto k = (mode + 1) * waveNumber;
                    slope += modes_[mode].displacement * (k * std::cos(k * x));
                }
                // A sliding contact samples a new section of the deflected wire.
                surface.velocity += slope * -target.axialVelocity;
            }
            const auto relative = states[i].midpoint + surface.velocity - sum(weights, &Mode::midpoint);
            if (std::max(surface.overlap, surface.overlap + step_ * relative.dot(surface.normal)) < -contactMargin)
                continue;
            auto material = tool.spec.material;
            material.stiffness *= materialScale;
            material.damping *= materialScale;
            if (distributed) {
                material.stiffness *= padWeights[sample];
                material.damping *= padWeights[sample];
                material.tangentialResistance *= padWeights[sample];
            }
            contacts_.push_back({offset, -1, static_cast<int>(i), surface.normal, surface.overlap,
                                 material, toolMobilities_[port], {}, surface.velocity});
        }
    }
}

StepResult String::finish(std::span<Tool> tools, bool converged) {
    const auto oldEnergy = energy();
    const auto endStrain = spec_.axialRigidity > 0 ? strain(step_) : 0;
    const auto endpointTension = tension_ + spec_.axialRigidity * endStrain / (2 * spec_.length);
    StepResult result;
    result.contactConverged = converged;
    result.instantaneousTension = endpointTension;
    for (const auto& contact : contacts_) {
        const auto normalLoad = contact.force.dot(contact.normal);
        result.maximumContact = std::max(result.maximumContact, normalLoad);
        result.stringWork += step_ * contact.force.dot(sum(basis(contact), &Mode::midpoint));
        if (contact.tool >= 0) tools[contact.tool].stringReaction += contact.force * -1;
        if (contact.fret >= 0 && normalLoad > .015) {
            // Fret indices increase from nut to bridge. The bridgewardmost
            // loaded contact defines the prospective speaking segment.
            if (contact.fret + 1 > result.supportingFret) {
                result.supportingFret = contact.fret + 1;
                ++result.touchingFrets;
            }
        }
    }
    for (auto& mode : modes_) {
        result.stringLoss += step_ * modalMass_ * mode.decay * mode.midpoint.dot(mode.midpoint);
        mode.displacement += mode.midpoint * step_;
        mode.velocity = mode.midpoint * 2 - mode.velocity;
        result.bridgeForce -= mode.displacement.down * (mode.fretSlope * endpointTension + mode.bendingForceWeight);
    }
    result.stringEnergy = energy();
    result.midpointResidual = result.stringEnergy - oldEnergy - result.stringWork + result.stringLoss;
    return result;
}

StepResult String::step(std::span<Tool> tools, std::span<const ToolTarget> targets) {
    predictTools(step_, tools, targets, toolSteps_);
    predict(tools, targets, toolSteps_, {});
    bool converged = false;
    for (int sweep = 0; sweep < contactSweeps && !converged; ++sweep)
        converged = solveContactSweep(toolSteps_) < forceTolerance;
    const auto result = finish(tools, converged);
    advanceTools(step_, tools, toolSteps_);
    return result;
}

Guitar::Guitar(double sampleRate, std::size_t modes, std::vector<StringSetup> strings)
    : step_(1 / sampleRate) {
    if (strings.empty()) throw std::invalid_argument("A guitar needs at least one string");
    strings_.reserve(strings.size());
    origins_.reserve(strings.size());
    acrossSlopes_.reserve(strings.size());
    for (auto& setup : strings) {
        strings_.emplace_back(setup.wire, sampleRate, modes, std::move(setup.frets));
        origins_.push_back(setup.origin);
        acrossSlopes_.push_back(setup.acrossSlope);
    }
    results_.resize(strings.size());
    toolSteps_.reserve(8);
    constexpr int intervals = 40;
    for (std::size_t first = 0; first < strings.size(); ++first) {
        for (std::size_t second = first + 1; second < strings.size(); ++second) {
            if (strings[first].contactRadius <= 0 || strings[second].contactRadius <= 0) continue;
            const auto length = std::min(strings[first].wire.length, strings[second].wire.length);
            const auto nutGap = (stringOrigin(second) - stringOrigin(first)).across;
            const auto endGap = (stringOrigin(second, length) - stringOrigin(first, length)).across;
            const auto restGap = nutGap * endGap > 0 ? std::min(std::abs(nutGap), std::abs(endGap)) : 0;
            WirePair pair{first, second, strings[first].contactRadius + strings[second].contactRadius, restGap, {}};
            pair.sites.reserve(intervals - 1);
            for (int i = 1; i < intervals; ++i) {
                const auto x = length * i / intervals;
                auto a = strings_[first].prepareDisplacementTap(x);
                auto b = strings_[second].prepareDisplacementTap(x);
                const auto mobility = strings_[first].mobility(a) + strings_[second].mobility(b);
                const auto separation = stringOrigin(second, x) - stringOrigin(first, x);
                pair.sites.push_back({std::move(a), std::move(b), mobility, separation});
            }
            wirePairs_.push_back(std::move(pair));
        }
    }
    if (!wirePairs_.empty()) {
        acrossBounds_.resize(strings.size());
        speedBounds_.resize(strings.size());
        wireContacts_.reserve(wirePairs_.size());
    }
}

Vec2 Guitar::stringOrigin(std::size_t index, double x) const {
    return origins_.at(index) + Vec2{0, acrossSlopes_.at(index) * x};
}

void Guitar::predictWireContacts() {
    wireContacts_.clear();
    if (wirePairs_.empty()) return;
    for (std::size_t i = 0; i < strings_.size(); ++i) {
        acrossBounds_[i] = speedBounds_[i] = 0;
        for (const auto& mode : strings_[i].modes_) {
            acrossBounds_[i] += std::abs(mode.displacement.across);
            speedBounds_[i] += magnitude(mode.midpoint);
        }
    }
    for (const auto& pair : wirePairs_) {
        const auto pad = contactMargin + step_ * (speedBounds_[pair.first] + speedBounds_[pair.second]);
        if (pair.restAcrossGap > pair.radii + acrossBounds_[pair.first] + acrossBounds_[pair.second] + pad)
            continue;
        const auto& a = strings_[pair.first];
        const auto& b = strings_[pair.second];
        WireContact deepest{&pair, nullptr, {}, 0};
        double deepestForecast = -contactMargin;
        for (const auto& site : pair.sites) {
            const auto separation = site.restSeparation + b.displacement(site.secondBasis) - a.displacement(site.firstBasis);
            const auto distance = magnitude(separation);
            const auto overlap = pair.radii - distance;
            if (overlap < -pad) {
                if (deepest.site) wireContacts_.push_back(deepest);
                deepest.site = nullptr;
                deepestForecast = -contactMargin;
                continue;
            }
            const auto normal = distance > 1.e-12 ? separation * (1 / distance) : Vec2{0, 1};
            const auto closing = (a.sum(site.firstBasis, &String::Mode::midpoint)
                                - b.sum(site.secondBasis, &String::Mode::midpoint)).dot(normal);
            const auto forecast = std::max(overlap, overlap + step_ * closing);
            if (forecast > deepestForecast) {
                deepest = {&pair, &site, normal, overlap};
                deepestForecast = forecast;
            }
        }
        if (deepest.site) wireContacts_.push_back(deepest);
    }
}

double Guitar::solveWireContacts() {
    double change = 0;
    constexpr ContactMaterial wireMaterial{1.2e8, 20, 0, 0, true};
    for (auto& contact : wireContacts_) {
        auto& a = strings_[contact.pair->first];
        auto& b = strings_[contact.pair->second];
        const auto& site = *contact.site;
        const auto closing = (a.sum(site.firstBasis, &String::Mode::midpoint)
                            - b.sum(site.secondBasis, &String::Mode::midpoint)).dot(contact.normal);
        const auto load = contactLoad(contact.overlap, closing + contact.load * site.mobility,
                                      site.mobility, step_, wireMaterial);
        const auto delta = load - contact.load;
        contact.load = load;
        change = std::max(change, std::abs(delta));
        const auto forceOnB = contact.normal * delta;
        for (std::size_t i = 0; i < a.modes_.size(); ++i)
            a.modes_[i].midpoint += forceOnB * (-site.firstBasis[i] * a.modes_[i].mobility);
        for (std::size_t i = 0; i < b.modes_.size(); ++i)
            b.modes_[i].midpoint += forceOnB * (site.secondBasis[i] * b.modes_[i].mobility);
    }
    return change;
}

double Guitar::wireContactLoad(std::size_t first, std::size_t second) const {
    if (first > second) std::swap(first, second);
    double load = 0;
    for (const auto& contact : wireContacts_)
        if (contact.pair->first == first && contact.pair->second == second) load += contact.load;
    return load;
}

std::span<const StepResult> Guitar::step(std::span<Tool> tools, std::span<const ToolTarget> targets) {
    String::predictTools(step_, tools, targets, toolSteps_);
    for (std::size_t i = 0; i < strings_.size(); ++i)
        strings_[i].predict(tools, targets, toolSteps_, origins_[i], acrossSlopes_[i]);
    predictWireContacts();
    bool converged = false;
    for (int sweep = 0; sweep < contactSweeps && !converged; ++sweep) {
        double change = 0;
        for (auto& string : strings_) change = std::max(change, string.solveContactSweep(toolSteps_));
        change = std::max(change, solveWireContacts());
        converged = change < forceTolerance;
    }
    for (std::size_t i = 0; i < strings_.size(); ++i)
        results_[i] = strings_[i].finish(tools, converged);
    for (const auto& contact : wireContacts_) {
        const auto& pair = *contact.pair;
        const auto impulse = contact.normal * (step_ * contact.load);
        const auto workFirst = -impulse.dot(strings_[pair.first].sum(contact.site->firstBasis, &String::Mode::midpoint));
        const auto workSecond = impulse.dot(strings_[pair.second].sum(contact.site->secondBasis, &String::Mode::midpoint));
        results_[pair.first].stringWork += workFirst;
        results_[pair.first].midpointResidual -= workFirst;
        results_[pair.second].stringWork += workSecond;
        results_[pair.second].midpointResidual -= workSecond;
        results_[pair.first].stringContactLoad += contact.load;
        results_[pair.second].stringContactLoad += contact.load;
    }
    String::advanceTools(step_, tools, toolSteps_);
    return results_;
}

Vec2 String::displacement(double x) const {
    Vec2 result;
    const auto angle = pi * std::clamp(x, 0.0, spec_.length) / spec_.length;
    for (std::size_t i = 0; i < modes_.size(); ++i)
        result += modes_[i].displacement * std::sin((i + 1) * angle);
    return result;
}

std::vector<double> String::prepareDisplacementTap(double x) const {
    std::vector<double> weights(modes_.size());
    makeBasis(x, weights);
    return weights;
}

Vec2 String::displacement(std::span<const double> weights) const {
    if (weights.size() != modes_.size())
        throw std::invalid_argument("Displacement tap does not match the string");
    return sum(weights, &Mode::displacement);
}

Vec2 String::velocity(double x) const {
    return averageVelocity(x, 0);
}

Vec2 String::averageVelocity(double x, double width) const {
    Vec2 result;
    const auto low = std::clamp(x - width * .5, 0.0, spec_.length);
    const auto high = std::clamp(x + width * .5, 0.0, spec_.length);
    for (std::size_t i = 0; i < modes_.size(); ++i) {
        const auto k = (i + 1) * pi / spec_.length;
        const auto shape = high > low ? (std::cos(k * low) - std::cos(k * high)) / (k * (high - low))
                                     : std::sin(k * low);
        result += modes_[i].velocity * shape;
    }
    return result;
}

double String::toolNormalLoad(std::size_t tool) const {
    double normal = 0;
    for (const auto& contact : contacts_) {
        if (contact.tool >= 0 && static_cast<std::size_t>(contact.tool) == tool)
            normal += contact.force.dot(contact.normal);
    }
    return normal;
}

double String::modalFrequency(std::size_t order) const {
    return std::sqrt(modes_.at(order - 1).omegaSquared) / (2 * pi);
}

double String::energy() const {
    double total = 0;
    for (const auto& mode : modes_)
        total += mode.velocity.dot(mode.velocity) + mode.omegaSquared * mode.displacement.dot(mode.displacement);
    const auto extension = spec_.axialRigidity > 0 ? strain(0) : 0;
    return .5 * modalMass_ * total + spec_.axialRigidity * extension * extension / (8 * spec_.length);
}

void String::exciteMode(std::size_t order, Vec2 displacement, Vec2 velocity) {
    auto& mode = modes_.at(order - 1);
    mode.displacement = displacement;
    mode.velocity = velocity;
}

}  // namespace vg
