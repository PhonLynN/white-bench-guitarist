#pragma once

#include <array>
#include <cstdint>

namespace sb {
struct PerformanceIndicators {
    using Frame=std::array<std::uint32_t,6>;
    static constexpr int fretBits=25;
    static constexpr std::uint32_t fretMask=(std::uint32_t{1}<<fretBits)-1;
    Frame latest{};
    std::uint64_t previous=0;
    bool started=false;

    static double thirtySecondSamples(double sampleRate,double bpm) {
        return sampleRate*60./(bpm*8.);
    }

    void strike(int string,int fret,std::uint64_t sample,double groupSamples) {
        if(string<0 || string>=static_cast<int>(latest.size()) || fret<0 || fret>=fretBits) return;
        if(!started || static_cast<double>(sample-previous)>=groupSamples) latest={};
        latest[string]|=std::uint32_t{1}<<fret;
        previous=sample;
        started=true;
    }

    Frame withRings(const std::array<int,6>& soundingFrets) const {
        auto frame=latest;
        for(std::size_t i=0;i<frame.size();++i)
            if(soundingFrets[i]>=0 && soundingFrets[i]<fretBits)
                frame[i]|=static_cast<std::uint32_t>(soundingFrets[i]+1)<<fretBits;
        return frame;
    }
};
}
