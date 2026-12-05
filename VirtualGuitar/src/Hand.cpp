#include "vg/Hand.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace vg {
namespace {

double norm(HandPoint point) { return std::sqrt(point.dot(point)); }

double follow(double current, double goal, double step) {
    return current + std::clamp(goal - current, -step, step);
}

FingerJoints limit(FingerJoints angles, const FingerAnatomy& finger) {
    return {std::clamp(angles.splay, finger.minimum.splay, finger.maximum.splay),
            std::clamp(angles.baseFlex, finger.minimum.baseFlex, finger.maximum.baseFlex),
            std::clamp(angles.middleFlex, finger.minimum.middleFlex, finger.maximum.middleFlex),
            std::clamp(angles.tipFlex, finger.minimum.tipFlex, finger.maximum.tipFlex)};
}

FingerJoints approach(FingerJoints current, FingerJoints goal, double limit) {
    return {follow(current.splay, goal.splay, limit), follow(current.baseFlex, goal.baseFlex, limit),
            follow(current.middleFlex, goal.middleFlex, limit), follow(current.tipFlex, goal.tipFlex, limit)};
}

HandPoint segment(double length, double splay, double flex) {
    const auto extension = length * std::cos(flex);
    return {extension * std::sin(splay), length * std::sin(flex), extension * std::cos(splay)};
}

std::array<HandPoint, 4> bones(const FingerAnatomy& anatomy, FingerJoints angles) {
    std::array points{anatomy.base, HandPoint{}, HandPoint{}, HandPoint{}};
    double flex = angles.baseFlex;
    const std::array added{angles.middleFlex, angles.tipFlex, 0.};
    for (std::size_t j = 0; j < added.size(); ++j) {
        points[j + 1] = points[j] + segment(anatomy.lengths[j], angles.splay, flex);
        flex += added[j];
    }
    return points;
}

FingerJoints solveFinger(const FingerAnatomy& anatomy, HandPoint target) {
    const auto offset = target - anatomy.base;
    const auto splay = std::clamp(std::atan2(offset.x, offset.across), anatomy.minimum.splay, anatomy.maximum.splay);
    const auto along = std::max(0., offset.x * std::sin(splay) + offset.across * std::cos(splay));
    const auto reach = std::hypot(along, offset.down);
    const auto bent = [&](double flex) {
        const auto tip = std::clamp(anatomy.tipCoupling * flex, anatomy.minimum.tipFlex, anatomy.maximum.tipFlex);
        return segment(anatomy.lengths[0], 0, 0) + segment(anatomy.lengths[1], 0, flex)
            + segment(anatomy.lengths[2], 0, flex + tip);
    };
    double low = std::max(0., anatomy.minimum.middleFlex);
    double high = anatomy.maximum.middleFlex;
    for (int i = 0; i < 20; ++i) {
        const auto angle = (low + high) * .5;
        if (norm(bent(angle)) > reach) low = angle;
        else high = angle;
    }
    const auto middle = (low + high) * .5;
    const auto chord = bent(middle);
    return limit({splay, std::atan2(offset.down, along) - std::atan2(chord.down, chord.across),
                  middle, anatomy.tipCoupling * middle}, anatomy);
}

double pointToSegment(HandPoint point, HandPoint a, HandPoint b) {
    const auto edge = b - a;
    const auto position = std::clamp((point - a).dot(edge) / std::max(1.e-15, edge.dot(edge)), 0., 1.);
    return norm(point - (a + edge * position));
}

bool intersects(const FingerState& first, const FingerState& second, double clearance) {
    for (std::size_t a = 0; a < 3; ++a) {
        for (std::size_t b = 0; b < 3; ++b) {
            const auto p = first.points[a], q = second.points[b];
            const auto pEnd = first.points[a + 1], qEnd = second.points[b + 1];
            if (pointToSegment(p, q, qEnd) < clearance || pointToSegment(pEnd, q, qEnd) < clearance ||
                pointToSegment(q, p, pEnd) < clearance || pointToSegment(qEnd, p, pEnd) < clearance) return true;
            const auto u = pEnd - p, v = qEnd - q, w = p - q;
            const auto uu = u.dot(u), vv = v.dot(v), uv = u.dot(v);
            const auto determinant = uu * vv - uv * uv;
            if (determinant <= 1.e-15) continue;
            const auto alongU = (uv * v.dot(w) - vv * u.dot(w)) / determinant;
            const auto alongV = (uu * v.dot(w) - uv * u.dot(w)) / determinant;
            if (alongU > 0 && alongU < 1 && alongV > 0 && alongV < 1 &&
                norm(w + u * alongU - v * alongV) < clearance) return true;
        }
    }
    return false;
}

ToolSpec pad() { return {.0032, .0035, 6500, 5.5, {1.2e6, 125, .65}}; }

HandAnatomy makeHand(bool left) {
    HandAnatomy hand;
    hand.forwardSign = left ? -1 : 1;
    hand.wristSpeed = left ? 1.25 : 4.0;
    constexpr std::array bases{-.041, -.025, -.008, .009, .026};
    constexpr std::array lengths{std::array{.028, .023, .018}, std::array{.043, .026, .020},
                                  std::array{.049, .030, .022}, std::array{.046, .028, .019},
                                  std::array{.036, .021, .016}};
    for (std::size_t i = 0; i < fingerCount; ++i) {
        hand.fingers[i] = {{bases[i], i == 0 ? .009 : 0., i == 0 ? -.005 : 0.}, lengths[i],
                           {i == 0 ? -1.65 : -.91, -1.76, 0, 0},
                           {i == 0 ? 1.65 : .91, 1.65, i == 0 ? 1.65 : 1.85, 1.05},
                           {i == 0 ? -.50 : 0., -.40, .52, .32}, 30., .60, .003, pad()};
    }
    hand.palmOffset = {0, .0115, -.020};
    hand.palm = {.0115, .035, 1800, 10., {2.7e5, 190, .6, .9, true}, .016, 0, .010};
    hand.pick = {.00044, .00020, 1100, .37, {4.e6, 13, .18}};
    return hand;
}

}  // namespace

HandPoint HandPoint::operator+(HandPoint b) const { return {x + b.x, down + b.down, across + b.across}; }
HandPoint HandPoint::operator-(HandPoint b) const { return {x - b.x, down - b.down, across - b.across}; }
HandPoint HandPoint::operator*(double scale) const { return {x * scale, down * scale, across * scale}; }
double HandPoint::dot(HandPoint b) const { return x * b.x + down * b.down + across * b.across; }

HandAnatomy HandAnatomy::fretting() { return makeHand(true); }
HandAnatomy HandAnatomy::picking() { return makeHand(false); }

Hand::Hand(HandAnatomy anatomy)
    : anatomy_(anatomy), axes_{HandPoint{1, 0, 0}, HandPoint{0, 1, 0},
                                HandPoint{0, 0, anatomy.forwardSign}} {
    if (std::abs(anatomy.forwardSign) != 1 || !(anatomy.wristSpeed > 0 && anatomy.wristAngularSpeed > 0))
        throw std::invalid_argument("Invalid wrist orientation or speed");
    for (const auto& finger : anatomy.fingers) {
        if (!std::ranges::all_of(finger.lengths, [](double length) { return length > 0; }) ||
            !(finger.minimum.splay <= finger.maximum.splay && finger.minimum.baseFlex <= finger.maximum.baseFlex &&
              0 <= finger.minimum.middleFlex && finger.minimum.middleFlex <= finger.maximum.middleFlex &&
              finger.maximum.middleFlex < std::numbers::pi && finger.minimum.tipFlex <= finger.maximum.tipFlex &&
              finger.tipCoupling >= 0 && finger.jointSpeed > 0 && finger.boneRadius > 0))
            throw std::invalid_argument("Invalid finger lengths, joint limits or speed");
    }
}

HandPoint Hand::world(HandPoint point) const {
    return pose_.wrist + axes_[0] * point.x + axes_[1] * point.down + axes_[2] * point.across;
}

HandPoint Hand::local(HandPoint point) const {
    const auto offset = point - pose_.wrist;
    return {offset.dot(axes_[0]), offset.dot(axes_[1]), offset.dot(axes_[2])};
}

std::span<const ToolTarget, handContactCount> Hand::step(const HandInput& input, double dt) {
    if (!(dt > 0 && std::isfinite(dt))) throw std::invalid_argument("Hand step must be finite and positive");
    if (!initialized_) pose_ = input.pose;
    const auto travel = input.pose.wrist - pose_.wrist;
    const auto distance = norm(travel);
    if (distance > 0) pose_.wrist = pose_.wrist + travel * std::min(1., anatomy_.wristSpeed * dt / distance);
    const auto rotation = anatomy_.wristAngularSpeed * dt;
    pose_.yaw = follow(pose_.yaw, input.pose.yaw, rotation);
    pose_.pitch = follow(pose_.pitch, input.pose.pitch, rotation);
    pose_.roll = follow(pose_.roll, input.pose.roll, rotation);
    const auto yawCos = std::cos(pose_.yaw), yawSin = std::sin(pose_.yaw);
    const auto pitchCos = std::cos(pose_.pitch), pitchSin = std::sin(pose_.pitch);
    const auto rollCos = std::cos(pose_.roll), rollSin = std::sin(pose_.roll);
    const HandPoint width{yawCos, 0, -yawSin};
    const HandPoint forward{yawSin, 0, yawCos};
    const HandPoint down{0, 1, 0};
    const auto raised = down * pitchCos - forward * pitchSin;
    axes_ = {width * rollCos + raised * rollSin, raised * rollCos - width * rollSin,
             (forward * pitchCos + down * pitchSin) * anatomy_.forwardSign};

    auto commands = input.fingers;
    braceLoad_ = 0;
    double braceRequested = 0;
    if (input.thumbBrace) {
        const auto& brace = *input.thumbBrace;
        if (!(brace.firstX <= brace.lastX && brace.halfWidth >= 0))
            throw std::invalid_argument("Invalid neck brace limits");
        auto target = commands[0].tip.value_or(world({-.032, .036, .045}));
        const auto back = brace.neckBack + anatomy_.fingers[0].pad.radius;
        braceRequested = std::max(0., back - target.down + brace.depth);
        target.x = std::clamp(target.x, brace.firstX, brace.lastX);
        target.across = std::clamp(target.across, brace.acrossCenter - brace.halfWidth, brace.acrossCenter + brace.halfWidth);
        target.down = std::max(target.down, back);
        commands[0] = {target, {}, false};
    }

    const auto previous = fingers_;
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const auto& anatomy = anatomy_.fingers[i];
        const auto& command = commands[i];
        auto requested = limit(command.joints.value_or(anatomy.rest), anatomy);
        if (command.tip) {
            const auto goal = local(*command.tip);
            const auto delta = tipGoals_[i] ? goal - *tipGoals_[i] : HandPoint{1, 0, 0};
            if (delta.dot(delta) > 1.e-18) {
                tipGoals_[i] = goal;
                solvedGoals_[i] = solveFinger(anatomy, goal);
            }
            requested = solvedGoals_[i];
        }
        auto& state = fingers_[i];
        state.joints = initialized_ ? approach(state.joints, requested, anatomy.jointSpeed * dt) : requested;
        state.points = bones(anatomy, state.joints);
        state.interferes = false;
    }
    const auto posed = [](const FingerInput& command) { return command.contact || command.tip || command.joints; };
    for (std::size_t i = 0; i < commands.size(); ++i) {
        if (!posed(commands[i])) continue;
        for (std::size_t j = 0; j < i; ++j) {
            if (!posed(commands[j]) || (input.grip && j == 0 && i == 1)) continue;
            const auto clearance = anatomy_.fingers[i].boneRadius + anatomy_.fingers[j].boneRadius;
            if (!intersects(fingers_[j], fingers_[i], clearance)) continue;
            if (initialized_) {
                fingers_[i].joints = previous[i].joints;
                fingers_[i].points = bones(anatomy_.fingers[i], previous[i].joints);
            }
            fingers_[i].interferes = true;
            break;
        }
    }

    // A planted thumb constrains the whole hand's motion into the back of the neck.
    if (input.thumbBrace) {
        const auto& brace = *input.thumbBrace;
        const auto tip = world(fingers_[0].points.back());
        const auto allowed = brace.neckBack + anatomy_.fingers[0].pad.radius;
        if (tip.x >= brace.firstX && tip.x <= brace.lastX && std::abs(tip.across - brace.acrossCenter) <= brace.halfWidth) {
            const auto penetration = std::max(0., allowed - tip.down);
            const auto compression = std::max(0., allowed + braceRequested - tip.down);
            braceLoad_ = compression * anatomy_.fingers[0].pad.gripStiffness;
            pose_.wrist.down += penetration;
        }
    }
    const auto place = [&](std::size_t slot, HandPoint point, bool active, double angle = 0) {
        const auto speed = initialized_ ? (point - previous_[slot]) * (1 / dt) : HandPoint{};
        const auto turn = initialized_ && slot == 6 && targets_[slot].x > 0 && active
            ? std::remainder(angle - previousAngle_, 2 * std::numbers::pi) / dt : 0;
        targets_[slot] = {active ? point.x : -1., {point.down, point.across}, {speed.down, speed.across},
                          angle, turn, speed.x};
        previous_[slot] = point;
    };
    for (std::size_t i = 0; i < commands.size(); ++i) {
        auto& state = fingers_[i];
        for (auto& joint : state.points) joint = world(joint);
        const auto tip = state.points.back();
        state.targetError = commands[i].tip ? norm(tip - *commands[i].tip) : 0;
        const auto active = commands[i].contact && !state.interferes;
        if (commands[i].surface == FingerSurface::side) {
            const auto near = state.points[0] + (state.points[1] - state.points[0]) * .15;
            const auto half = (tip - near) * .5;
            place(i, near + half, active);
            targets_[i].strip = ContactStrip{half.x, {half.down, half.across}};
        } else {
            place(i, tip, active);
        }
    }
    place(5, world(anatomy_.palmOffset), input.palmContact);
    auto pick = pose_.wrist;
    bool gripClosed = false;
    double angle = 0;
    if (input.grip) {
        const auto thumb = fingers_[0].points.back();
        const auto index = fingers_[1].points.back();
        pick = index + world(input.grip->edgeFromIndex) - pose_.wrist;
        gripClosed = norm(thumb - index) <= input.grip->maximumGap;
        const auto edge = axes_[1] * std::cos(input.grip->angle) + axes_[2] * std::sin(input.grip->angle);
        angle = std::atan2(edge.across, edge.down);
    }
    place(6, pick, gripClosed, angle);
    previousAngle_ = angle;
    initialized_ = true;
    return targets_;
}

GuitarHands::GuitarHands(HandAnatomy left, HandAnatomy right) : left_(left), right_(right) {
    for (const auto isRight : {false, true}) {
        const auto offset = isRight ? handContactCount : 0U;
        const auto& anatomy = isRight ? right : left;
        for (std::size_t i = 0; i < fingerCount; ++i) tools_[offset + i].spec = anatomy.fingers[i].pad;
        tools_[offset + 5].spec = anatomy.palm;
        tools_[offset + 6].spec = anatomy.pick;
    }
}

std::span<const StepResult> GuitarHands::step(Guitar& guitar, const HandInput& left, const HandInput& right) {
    const auto seconds = guitar.stepSeconds();
    std::ranges::copy(left_.step(left, seconds), targets_.begin());
    std::ranges::copy(right_.step(right, seconds), targets_.begin() + handContactCount);
    if (!initialized_) {
        for (std::size_t i = 0; i < tools_.size(); ++i) tools_[i].position = targets_[i].position;
        initialized_ = true;
    }
    return guitar.step(tools_, targets_);
}

const Tool& GuitarHands::tool(bool right, HandContact contact) const {
    return tools_.at((right ? handContactCount : 0U) + static_cast<std::size_t>(contact));
}

double GuitarHands::normalLoad(const Guitar& guitar, std::size_t string, bool right, HandContact contact) const {
    return guitar.string(string).toolNormalLoad((right ? handContactCount : 0U) + static_cast<std::size_t>(contact));
}

}  // namespace vg
