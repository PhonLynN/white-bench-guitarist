#pragma once

#include <array>
#include <vector>
#include "StringPhysics.h"

namespace sb {
struct Velocity {
    float normal=0, lateral=0;
    Velocity operator+(Velocity b) const { return {normal+b.normal,lateral+b.lateral}; }
    Velocity operator-(Velocity b) const { return {normal-b.normal,lateral-b.lateral}; }
    Velocity operator*(float gain) const { return {normal*gain,lateral*gain}; }
};

class Rail {
public:
    struct Tap {
        int first;
        std::array<float,4> weights;
        float squaredNorm() const {
            float sum=0;
            for(const auto weight:weights) sum+=weight*weight;
            return sum;
        }
    };
    void prepare(std::size_t samples) {
        data.assign(samples,{});
        mask=static_cast<int>(samples-1);
        cursor=0;
    }
    void clear() { std::fill(data.begin(),data.end(),Velocity{}); }
    void advance(Velocity sample) { data[cursor]=sample; cursor=(cursor+1)&mask; }
    Velocity sample(int age) const { return data[(cursor-age)&mask]; }
    void set(int age,Velocity value) { data[(cursor-age)&mask]=value; }
    static Tap interpolation(float delay) {
        const int whole=static_cast<int>(delay);
        const auto t=delay-whole;
        if(whole==1) return {whole,{1.f-t,t,0,0}};
        return {whole-1,{-t*(t-1.f)*(t-2.f)/6.f,(t+1.f)*(t-1.f)*(t-2.f)*.5f,
            -(t+1.f)*t*(t-2.f)*.5f,(t+1.f)*t*(t-1.f)/6.f}};
    }
    Velocity read(float delay) const {
        return read(interpolation(delay));
    }
    Velocity read(const Tap& point) const {
        Velocity result;
        for(int j=0;j<4;++j) result=result+sample(point.first+j)*point.weights[j];
        return result;
    }
    void inject(const Tap& point,Velocity value) {
        for(int j=0;j<4;++j) {
            const auto age=point.first+j;
            set(age,sample(age)+value*point.weights[j]);
        }
    }
private:
    std::vector<Velocity> data;
    int cursor=0,mask=0;
};

struct FractionalReflection {
    Velocity state{};
    float delay=0;
    int tap=0;

    Velocity read(const Rail& rail,float nextDelay) {
        const auto nextTap=static_cast<int>(nextDelay-.5f);
        const auto fraction=nextDelay-nextTap;
        const auto coefficient=(1.f-fraction)/(1.f+fraction);
        const auto transmission=std::sqrt(1.f-coefficient*coefficient);
        // Rebase only when the integer tap changes. Between changes the
        // orthogonal update preserves wave energy even as the delay varies.
        if(nextTap!=tap) {
            const auto previous=rail.read((tap==0 ? nextDelay : delay)+1.f);
            state=(rail.sample(nextTap+1)-previous*coefficient)*(1.f/transmission);
        }
        tap=nextTap;
        delay=nextDelay;
        const auto input=rail.sample(tap);
        const auto output=input*coefficient+state*transmission;
        state=input*transmission-state*coefficient;
        return output;
    }
};

struct ElectricStringLoss {
    Velocity memory{};
    float b0=1,b1=0,a1=0;

    void tune(float rate,float fundamental,bool wound,float mute) {
        // Effective decay (dB/s) from the 01/02 bridge DI takes, FreePats
        // FSBS Electric Guitar Direct. Reproduce via Tests/MeasureStratDecay.py.
        const auto floor=wound ? 3.3256 : 9.0051;
        const auto span=wound ? 130.2533 : 39.7228;
        const auto corner=wound ? 9190.6 : 7120.;
        const auto dc=std::pow(10.,-floor/(20.*fundamental))*std::exp(-34.*mute*mute/fundamental);
        const auto high=dc*std::pow(10.,-span/(20.*fundamental));
        const auto warped=std::tan(pi*std::min<double>(corner,.45*rate)/rate);
        const auto denominator=1.+warped;
        b0=static_cast<float>((dc*warped+high)/denominator);
        b1=static_cast<float>((dc*warped-high)/denominator);
        a1=static_cast<float>((warped-1.)/denominator);
    }

    Velocity tick(Velocity input) {
        const auto output=input*b0+memory;
        memory=input*b1-output*a1;
        return output;
    }

    double phaseDelay(double angle) const {
        const auto c=std::cos(angle), s=std::sin(angle);
        return (std::atan2(a1*-s,1.+a1*c)-std::atan2(b1*-s,b0+b1*c))/angle;
    }
};

struct LoopFilter {
    Velocity previous{}, older{}, dispersed{};
    float loss=1, highLoss=0, dispersion=0, transmission=1;
    ElectricStringLoss electricLoss;
    void setDispersion(float coefficient) {
        dispersion=coefficient;
        transmission=std::sqrt(1.f-dispersion*dispersion);
    }
    Velocity reflect(Velocity input,bool electric) {
        const auto band=electric ? electricLoss.tick(input)
            : (input+older)*(.5f*highLoss)+previous*(1.f-highLoss);
        older=previous;
        previous=input;
        const auto output=band*dispersion+dispersed*transmission;
        dispersed=band*transmission-dispersed*dispersion;
        return output*(electric ? -1.f : -loss);
    }
    void clear() { previous=older=dispersed=electricLoss.memory={}; }
    void attenuate(float gain) {
        previous=previous*gain;
        older=older*gain;
        dispersed=dispersed*gain;
        electricLoss.memory=electricLoss.memory*gain;
    }
};

class TravelingString {
public:
    struct ContactPoint {
        Rail::Tap towardFret,towardBridge;
        Velocity freeVelocity;
        float mobility;
    };
    FixedString physical{};
    float travel=0, impedance=0, delayTarget=0, frequency=0;

    void prepare(double sampleRate) {
        rate=static_cast<float>(sampleRate);
        const auto maximum=4+static_cast<int>(sampleRate/(2*hertz(12)));
        std::size_t capacity=16;
        while(capacity<static_cast<std::size_t>(maximum)) capacity*=2;
        toFret.prepare(capacity);
        toBridge.prepare(capacity);
        scratch.resize(capacity);
        clear();
    }
    void clear() { toFret.clear(); toBridge.clear(); termination.clear(); bridgeReflection=fretReflection={}; }

    void tune(const Wire& wire,float length,float hz,float palmMute,bool changeFret,bool solidBody=false) {
        physical=FixedString::tuned(wire,length,hz);
        const bool electric=solidBody && !wire.nylon();
        if(electric!=widebandReflection) {
            termination.clear();
            bridgeReflection=fretReflection={};
        }
        widebandReflection=electric;
        impedance=static_cast<float>(std::sqrt(physical.tension*physical.massPerLength));
        frequency=hz;
        const auto roundTrip=rate/hz;
        const auto w=static_cast<float>(2*pi*hz/rate);
        const auto dispersionBand=std::min(.16f*rate,std::max(4200.f,3.f*hz));
        const auto wBand=static_cast<float>(2*pi*dispersionBand/rate);
        const auto k=pi/physical.length;
        const auto bending=physical.flexuralRigidity*k*k/physical.tension;
        const auto n=dispersionBand/hz;
        const auto delayReduction=roundTrip*(1.-std::sqrt((1.+bending)/(1.+bending*n*n)));
        const auto phaseDelay=[](float lowDelay,float angle) {
            return 2.f*std::atan(lowDelay*std::tan(.5f*angle))/angle;
        };
        if(electric) termination.electricLoss.tune(rate,hz,wire.wound(),palmMute);
        const auto lossDelay=electric ? termination.electricLoss.phaseDelay(w) : 1.;
        const auto lossDispersion=electric ? lossDelay-termination.electricLoss.phaseDelay(wBand) : 0.;
        float low=1.f, high=std::max(1.f,std::min(5.f,.2f*roundTrip));
        for(int i=0;i<12;++i) {
            const auto mid=.5f*(low+high);
            if(phaseDelay(mid,w)-phaseDelay(mid,wBand)<delayReduction-lossDispersion) low=mid;
            else high=mid;
        }
        const auto delay=.5f*(low+high);
        termination.setDispersion((1.f-delay)/(1.f+delay));
        delayTarget=std::max(3.6f,static_cast<float>(.5*(roundTrip-lossDelay-phaseDelay(delay,w))));
        if(changeFret && travel>0) remap(delayTarget);
        if(changeFret || travel==0) travel=delayTarget;

        if(electric) return;
        constexpr double viscosity=1.8e-5, airDensity=1.2;
        const auto resistance=2*pi*(viscosity+wire.diameter()*std::sqrt(pi*viscosity*airDensity*hz));
        const auto decay=resistance/(2.*physical.massPerLength)+pi*hz*(wire.nylon()?.0012:.00020)
            +(wire.wound()?.14:0.)+palmMute*palmMute*34.;
        termination.loss=static_cast<float>(std::exp(-decay/hz));
        termination.highLoss=std::min(.85f,(wire.nylon()?.23f:(wire.wound()?.13f:.085f))*(48000.f/rate)*(48000.f/rate)
            +.46f*palmMute);
    }

    void updateDelay(float fractionalShift) {
        const auto next=std::max(3.6f,delayTarget/(1.f+fractionalShift));
        travel+=std::clamp((next-travel)*.12f,-.5f,.5f);
    }
    Velocity incidentAtBridge() {
        return widebandReflection ? bridgeReflection.read(toBridge,travel) : toBridge.read(travel);
    }
    Velocity at(float x) const { return toFret.read(tap(x))+toBridge.read(tap(1.f-x)); }
    void advance(Velocity incident,Velocity bridgeVelocity) {
        const auto fretIncident=widebandReflection ? fretReflection.read(toFret,travel) : toFret.read(travel);
        toFret.advance(bridgeVelocity-incident);
        toBridge.advance(termination.reflect(fretIncident,widebandReflection));
    }
    ContactPoint contactAt(float x) const {
        const auto towardFret=Rail::interpolation(tap(x));
        const auto towardBridge=Rail::interpolation(tap(1.f-x));
        const auto mobility=.5f*(towardFret.squaredNorm()+towardBridge.squaredNorm())/impedance;
        return {towardFret,towardBridge,toFret.read(towardFret)+toBridge.read(towardBridge),mobility};
    }
    void applyForce(const ContactPoint& point,Velocity force) {
        const auto increment=force*(.5f/impedance);
        // The transpose of the velocity read deposits the same discrete work.
        toFret.inject(point.towardFret,increment);
        toBridge.inject(point.towardBridge,increment);
    }

    // A triangular displacement at rest has equal out- and in-going displacement
    // waves. Their velocities are the oppositely signed spatial derivatives.
    void pluck(float position,Velocity depth,float edgeWidth) {
        const auto speed=static_cast<float>(2.*physical.length*frequency);
        const auto slopes=[position,edgeWidth,speed,this](float x) {
            const auto u=std::clamp(.5f+(x-position)/edgeWidth,0.f,1.f);
            const auto bezier=u*u*(3.f-2.f*u);
            return .5f*speed/static_cast<float>(physical.length)*((1.f-bezier)/position-bezier/(1.f-position));
        };
        const int samples=static_cast<int>(std::ceil(travel))+2;
        for(int age=1;age<=samples;++age) {
            const auto x=age/travel;
            toFret.set(age,toFret.sample(age)-depth*slopes(x));
            toBridge.set(age,toBridge.sample(age)+depth*slopes(1.f-x));
        }
    }
    void attenuate(float gain) {
        for(int age=1;age<=static_cast<int>(std::ceil(travel))+3;++age) {
            toFret.set(age,toFret.sample(age)*gain);
            toBridge.set(age,toBridge.sample(age)*gain);
        }
        termination.attenuate(gain);
        bridgeReflection.state=bridgeReflection.state*gain;
        fretReflection.state=fretReflection.state*gain;
    }
    float stretch() const {
        float sum=0;
        constexpr int points=16;
        for(int j=0;j<points;++j) {
            const auto x=(j+.5f)/points;
            const auto slopes=toBridge.read(tap(1.f-x))-toFret.read(tap(x));
            sum+=slopes.normal*slopes.normal+slopes.lateral*slopes.lateral;
        }
        const auto speed=2.*physical.length*frequency;
        return static_cast<float>(.5*sum/(points*speed*speed));
    }
private:
    Rail toFret,toBridge;
    LoopFilter termination;
    FractionalReflection bridgeReflection,fretReflection;
    std::vector<Velocity> scratch;
    float rate=48000;
    bool widebandReflection=false;

    float tap(float position) const { return std::clamp(position*travel,1.01f,travel-1.01f); }
    void remap(float next) {
        const int samples=static_cast<int>(std::ceil(next))+3;
        for(int age=1;age<=samples;++age) {
            const auto from=age+travel-next;
            scratch[age]=from>=1.01f && from<=travel+2.f ? toBridge.read(from) : Velocity{};
            if(age>travel+2.f) toFret.set(age,{});
        }
        for(int age=1;age<=samples;++age) toBridge.set(age,scratch[age]);
    }
};
}
