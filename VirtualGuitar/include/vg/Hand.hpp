#pragma once

#include "vg/String.hpp"

#include <array>
#include <optional>

namespace vg {

// Guitar coordinates in metres, with x measured from the nut.
struct HandPoint {
    double x = 0, down = 0, across = 0;
    HandPoint operator+(HandPoint other) const;
    HandPoint operator-(HandPoint other) const;
    HandPoint operator*(double scale) const;
    double dot(HandPoint other) const;
};

enum class Finger : std::size_t { thumb, index, middle, ring, little };
enum class HandContact : std::size_t { thumb, index, middle, ring, little, palm, pick };
inline constexpr std::size_t fingerCount = 5;
inline constexpr std::size_t handContactCount = 7;

struct HandPose {
    HandPoint wrist;
    double yaw = 0, pitch = 0, roll = 0;
};

struct FingerJoints {
    double splay = 0, baseFlex = 0, middleFlex = 0, tipFlex = 0;
};

struct FingerAnatomy {
    HandPoint base;
    // The thumb chain starts at the metacarpal. The other chains start at the proximal phalanx.
    std::array<double, 3> lengths{};
    FingerJoints minimum, maximum, rest;
    double jointSpeed = 30;
    double tipCoupling = .60;
    double boneRadius = .003;
    ToolSpec pad;
};

struct HandAnatomy {
    std::array<FingerAnatomy, fingerCount> fingers;
    HandPoint palmOffset;
    ToolSpec palm;
    ToolSpec pick;
    double forwardSign = 1;
    double wristSpeed = 4.0;
    double wristAngularSpeed = 24;

    static HandAnatomy fretting();
    static HandAnatomy picking();
};

enum class FingerSurface { tip, side };

struct FingerInput {
    // A fingertip goal uses constrained IK. Joint angles are an alternative input.
    std::optional<HandPoint> tip;
    std::optional<FingerJoints> joints;
    bool contact = false;
    FingerSurface surface = FingerSurface::tip;
};

struct PickGrip {
    // Local offset from the index pad to the edge of the gripped pick.
    HandPoint edgeFromIndex;
    double angle = 0;
    // Max gap between the index and thumb at their opposed grip points.
    double maximumGap = .018;
};

struct ThumbBrace {
    double neckBack;
    double firstX, lastX, acrossCenter, halfWidth;
    double depth = 0;
};

struct HandInput {
    HandPose pose;
    std::array<FingerInput, fingerCount> fingers;
    bool palmContact = false; // Pressure follows the wrist pose and compliant palm geometry.
    std::optional<PickGrip> grip;
    std::optional<ThumbBrace> thumbBrace;
};

struct FingerState {
    FingerJoints joints;
    // Knuckle, middle joint, distal joint, and contact centre.
    std::array<HandPoint, 4> points{};
    double targetError = 0;
    bool interferes = false;
};

class Hand {
public:
    explicit Hand(HandAnatomy anatomy);
    std::span<const ToolTarget, handContactCount> step(const HandInput& input, double seconds);
    HandPoint world(HandPoint local) const;
    std::span<const FingerState, fingerCount> fingers() const { return fingers_; }
    const HandPose& pose() const { return pose_; }
    const HandAnatomy& anatomy() const { return anatomy_; }
    double braceLoad() const { return braceLoad_; }

private:
    HandPoint local(HandPoint world) const;
    HandAnatomy anatomy_;
    HandPose pose_;
    std::array<HandPoint, 3> axes_{};
    std::array<FingerState, fingerCount> fingers_{};
    std::array<std::optional<HandPoint>, fingerCount> tipGoals_{};
    std::array<FingerJoints, fingerCount> solvedGoals_{};
    std::array<ToolTarget, handContactCount> targets_{};
    std::array<HandPoint, handContactCount> previous_{};
    double previousAngle_ = 0;
    double braceLoad_ = 0;
    bool initialized_ = false;
};

// Owns the stable contact states for both hands. Every active contact shares the
// same Guitar step and receives the reaction from all strings that it touches.
class GuitarHands {
public:
    GuitarHands(HandAnatomy left = HandAnatomy::fretting(), HandAnatomy right = HandAnatomy::picking());
    std::span<const StepResult> step(Guitar& guitar, const HandInput& left, const HandInput& right);
    const Hand& left() const { return left_; }
    const Hand& right() const { return right_; }
    const Tool& tool(bool right, HandContact contact) const;
    double normalLoad(const Guitar& guitar, std::size_t string, bool right, HandContact contact) const;

private:
    Hand left_, right_;
    std::array<Tool, 2 * handContactCount> tools_{};
    std::array<ToolTarget, 2 * handContactCount> targets_{};
    bool initialized_ = false;
};

}  // namespace vg
