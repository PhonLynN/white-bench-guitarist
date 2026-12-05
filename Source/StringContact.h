#pragma once

#include <algorithm>
#include <cmath>

namespace sb {

// Solve F = k[delta]^(3/2) + c[delta]^(1/2)[delta']+ with the string's
// same-step reaction included in delta and delta'. Bracket the positive root.
inline float contactForce(float overlap,float approachSpeed,float stiffness,float damping,
                          float compliance,float mobility) {
    if(overlap<=0) return 0;
    const auto contact=[&](float force) {
        const auto compression=std::max(0.f,overlap-compliance*force);
        const auto approach=std::max(0.f,approachSpeed-mobility*force);
        return std::sqrt(compression)*(stiffness*compression+damping*approach);
    };
    float low=0, high=contact(0);
    for(int step=0;step<11;++step) {
        const auto mid=.5f*(low+high);
        if(mid<contact(mid)) low=mid;
        else high=mid;
    }
    return .5f*(low+high);
}

inline float frictionForce(float slipSpeed,float mobility,float pressure,float coefficient) {
    const auto limit=coefficient*pressure;
    return std::clamp(slipSpeed/mobility,-limit,limit);
}

}
