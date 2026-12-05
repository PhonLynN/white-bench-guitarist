#pragma once

#include "vg/Hand.hpp"

#include <algorithm>
#include <cmath>

// Converts the lab's motion curves to poses. The instrument sees only the hand contacts.
struct HandLab {
    static constexpr std::array contacts{vg::HandContact::pick, vg::HandContact::index, vg::HandContact::middle,
                                         vg::HandContact::ring, vg::HandContact::little, vg::HandContact::index};
    static constexpr vg::HandPoint thumbGrip{-.021, .012, .048};
    static constexpr vg::HandPoint indexGrip{-.016, .014, .051};
    static constexpr vg::HandPoint edgeOffset{-.0055, .004, .0055};
    vg::GuitarHands hands;
    vg::HandInput left{}, right{};
    explicit HandLab(std::span<const vg::Tool> previous)
        : hands(leftAnatomy(previous), rightAnatomy(previous)) {}
    HandLab(vg::HandAnatomy leftAnatomy, vg::HandAnatomy rightAnatomy)
        : hands(leftAnatomy, rightAnatomy) {}

    static vg::HandAnatomy leftAnatomy(std::span<const vg::Tool> tools) {
        auto anatomy = vg::HandAnatomy::fretting();
        for (std::size_t i = 1; i < std::min<std::size_t>(tools.size(), vg::fingerCount); ++i)
            anatomy.fingers[i].pad = tools[i].spec;
        return anatomy;
    }

    static vg::HandAnatomy rightAnatomy(std::span<const vg::Tool> tools) {
        auto anatomy = vg::HandAnatomy::picking();
        anatomy.pick = tools[0].spec;
        if (tools.size() >= contacts.size()) anatomy.fingers[1].pad = tools[5].spec;
        return anatomy;
    }

    static vg::HandPoint point(const vg::ToolTarget& target) {
        return {target.x, target.position.down, target.position.across};
    }

    void fret(std::span<const vg::ToolTarget> targets, std::span<const bool> sides = {}) {
        for (auto& finger : left.fingers) finger = {};
        const auto& anatomy = hands.left().anatomy();
        const auto anchor = std::ranges::find_if(targets, [](const auto& t) { return t.x > 0; });
        if (anchor == targets.end()) return;
        const auto& index = anatomy.fingers[1 + (anchor - targets.begin())];
        const auto centerReach = [](const auto& finger) {
            return (finger.lengths[0] * 1.15 + finger.lengths[1] + finger.lengths[2]) * .5;
        };
        const bool flat = !sides.empty() && sides[0];
        const auto offset = flat ? centerReach(index) : .064;
        left.pose.wrist = {anchor->x - index.base.x, flat ? anchor->position.down : .017,
                           anchor->position.across + offset};
        for (std::size_t i = 0; i < targets.size(); ++i) {
            if (targets[i].x <= 0) continue;
            const auto p = point(targets[i]);
            const auto& anatomyFinger = anatomy.fingers[i + 1];
            auto& input = left.fingers[i + 1];
            input.contact = true;
            if (i < sides.size() && sides[i]) {
                const auto reach = centerReach(anatomyFinger);
                input.joints = vg::FingerJoints{
                    std::asin(std::clamp((p.x - left.pose.wrist.x - anatomyFinger.base.x) / reach, -.85, .85)),
                    std::asin(std::clamp((p.down - left.pose.wrist.down) / reach, -.85, .85)), 0, 0};
                input.surface = vg::FingerSurface::side;
            } else {
                input.tip = p;
            }
        }
    }

    void pickAt(const vg::ToolTarget& target, double thumbContact = 0, vg::HandPoint edge = edgeOffset) {
        right = {};
        if (target.x <= 0) return;
        const auto tip = point(target);
        right.pose.wrist = tip - indexGrip - edge;
        const vg::HandPoint thumbShift{0, thumbContact, 0};
        right.fingers[0] = {right.pose.wrist + thumbGrip + thumbShift, {}, thumbContact != 0};
        right.fingers[1].tip = right.pose.wrist + indexGrip;
        right.grip = vg::PickGrip{edge, target.edgeAngle};
    }

    void fingerAt(const vg::ToolTarget& target) {
        right = {};
        const auto tip = point(target);
        right.pose.wrist = tip - vg::HandPoint{-.024, -.019, .065};
        right.fingers[1] = {tip, {}, true};
    }

    std::span<const vg::StepResult> step(vg::Guitar& guitar) {
        return hands.step(guitar, left, right);
    }

    const vg::Tool& tool(std::size_t slot) const {
        return hands.tool(slot == 0 || slot == 5, contacts[slot]);
    }

    double load(const vg::Guitar& guitar, std::size_t string, std::size_t slot) const {
        return hands.normalLoad(guitar, string, slot == 0 || slot == 5, contacts[slot]);
    }
};
