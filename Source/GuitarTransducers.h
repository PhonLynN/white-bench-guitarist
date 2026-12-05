#pragma once

#include "Waveguide.h"

namespace sb {
struct Stereo {
    float left=0,right=0;
    float mid() const { return .5f*(left+right); }
};

struct PickupCircuit {
    float b0=1,b1=0,b2=0,a1=0,a2=0,z1=0,z2=0;
    void prepare(int type,double rate) {
        z1=z2=0;
        if(type>=2) { b0=1; b1=b2=a1=a2=0; return; }
        const bool humbucker=type==1;
        const double resistance=humbucker ? 8200. : 6000.;
        const double inductance=humbucker ? 4.1 : 2.2;
        const double load=humbucker ? 430000. : 210000.;
        const double capacitance=600.e-12;
        const auto constant=resistance+load;
        const auto first=(inductance+resistance*load*capacitance)*2.*rate;
        const auto second=inductance*load*capacitance*4.*rate*rate;
        const auto divisor=constant+first+second;
        b0=b2=static_cast<float>(load/divisor);
        b1=2*b0;
        a1=static_cast<float>(2.*(constant-second)/divisor);
        a2=static_cast<float>((constant-first+second)/divisor);
    }
    float tick(float value) {
        const auto out=b0*value+z1;
        z1=b1*value-a1*out+z2;
        z2=b2*value-a2*out;
        return out;
    }
};

constexpr std::array<unsigned,6> pickupSelectorMasks{7,1,3,2,6,4};
inline bool selectorConnects(int selector,int slot) {
    return (pickupSelectorMasks[static_cast<std::size_t>(std::clamp(selector,0,5))]&(1u<<slot))!=0;
}

inline float stratPoleGap(int string) {
    constexpr std::array<float,6> gaps{.0020f,.00195f,.00190f,.00210f,.00172f,.00160f};
    return gaps[static_cast<std::size_t>(string)];
}

inline float stratMagneticSensitivity(const Wire& wire,int string) {
    if(wire.nylon()) return .035f;
    const auto core=wire.coreDiameter();
    const auto diameter=wire.diameter();
    // Effective magnetic area of the steel core plus part of the winding.
    // Pole geometry and local saturation make voltage grow more slowly than area.
    constexpr auto referenceDiameter=9.*.0000254;
    const auto area=(core*core+.18*(diameter*diameter-core*core))/(referenceDiameter*referenceDiameter);
    const auto response=std::pow(area,.55);
    const auto finitePole=response*std::sqrt(1.+1./25.)/std::sqrt(1.+response*response/25.);
    const auto gap=std::exp(-380.*(stratPoleGap(string)-.00160));
    return static_cast<float>(finitePole*gap);
}

inline float stratRegisterGain(int note) {
    // Whole-note weighted calibration of the stock Strat across bridge,
    // bridge+middle and neck. See Tests/MeasureStratDynamics.py.
    const auto pitch=std::clamp((note-40.f)/48.f,0.f,1.f);
    const auto decibels=(-1.69348f*pitch-18.88524f)*pitch+9.86599f;
    // Fixed DI headroom for six simultaneous maximum-velocity strings.
    constexpr auto outputHeadroomDb=18.f;
    return std::pow(10.f,(decibels-outputHeadroomDb)*.05f);
}

// Three Thevenin coil sources feeding the same jack and cable. Trapezoidal
// companion models keep the shared node voltage continuous between samples.
struct StratPickupCircuit {
    struct Coil {
        double conductance=0,inductorHistory=0,history=0;
    };
    std::array<Coil,3> coils{};
    double cableConductance=0,cableHistory=0,toneConductance=0,toneCapConductance=0,toneHistory=0;
    double nodeResistance=0;

    void prepare(double rate,unsigned connected,const std::array<int,3>& types) {
        *this={};
        double capacitance=470.e-12;
        double totalConductance=1./250000.+1./1000000.;
        constexpr double resistance[]{6300.,5800.,5700.};
        constexpr double inductance[]{2.5,2.20,2.15};
        for(int i=0;i<3;++i) {
            if((connected&(1u<<i))==0 || types[i]>=2) continue;
            const auto dcResistance=types[i]==1 ? 8200. : resistance[i];
            const auto stepInductance=2.*rate*(types[i]==1 ? 4.1 : inductance[i]);
            coils[i]={1./(stepInductance+dcResistance),stepInductance-dcResistance,0.};
            totalConductance+=coils[i].conductance;
            capacitance+=types[i]==1 ? 150.e-12 : 100.e-12;
        }
        cableConductance=2.*rate*capacitance;
        toneCapConductance=2.*rate*22.e-9;
        toneConductance=1./(250000.+1./toneCapConductance);
        nodeResistance=1./(totalConductance+cableConductance+toneConductance);
    }
    float tick(const std::array<float,3>& emf) {
        auto source=toneConductance*toneHistory-cableHistory;
        for(int i=0;i<3;++i) source+=coils[i].conductance*(emf[i]+coils[i].history);
        const auto voltage=nodeResistance*source;
        for(int i=0;i<3;++i) {
            auto& coil=coils[i];
            if(coil.conductance==0.) continue;
            const auto drop=emf[i]-voltage;
            const auto current=coil.conductance*(drop+coil.history);
            coil.history=drop+coil.inductorHistory*current;
        }
        cableHistory=-2.*cableConductance*voltage-cableHistory;
        toneHistory+=2.*toneConductance*(voltage-toneHistory)/toneCapConductance;
        return static_cast<float>(voltage);
    }
};

struct BodyMode {
    float position=0,velocity=0,freeVelocity=0;
    float fromPosition=0,fromVelocity=0,mobility=0,step=0;
    float radiation=0,spread=0;

    void prepare(double rate,float frequency,float width,float effectiveMass,float radiationGain,float direction) {
        const auto dt=1./rate;
        const auto omega=2.*rate*std::tan(pi*std::min<double>(frequency,.4*rate)/rate);
        const auto damping=pi*width;
        const auto k=omega*dt*.5;
        const auto denominator=1.+damping*dt+k*k;
        fromPosition=static_cast<float>(-dt*omega*omega/denominator);
        fromVelocity=static_cast<float>((1.-damping*dt-k*k)/denominator);
        step=static_cast<float>(dt*.5);
        mobility=static_cast<float>((dt*.5)/(effectiveMass*denominator));
        radiation=radiationGain*static_cast<float>(rate/omega);
        spread=direction;
        position=velocity=freeVelocity=0;
    }
    float predict() {
        // The port exchanges work at the midpoint of the trapezoidal step.
        freeVelocity=.5f*((1.f+fromVelocity)*velocity+fromPosition*position);
        return freeVelocity;
    }
    float update(float force) {
        const auto midpoint=freeVelocity+mobility*force;
        const auto next=2.f*midpoint-velocity;
        position+=2.f*step*midpoint;
        const auto pressure=(next-velocity)*radiation;
        velocity=next;
        return pressure;
    }
};

class GuitarBody {
public:
    struct SaddleLoad {
        float drive=0,impedance=0,plateDrive=0,crossImpedance=0,plateImpedance=0;
        void add(float force,float z,float participation) {
            drive+=force;
            impedance+=z;
            plateDrive+=participation*force;
            crossImpedance+=participation*z;
            plateImpedance+=participation*participation*z;
        }
    };
    struct Result { float bridgeVelocity,plateVelocity; Stereo sound; };

    void prepare(int body,int bridge,double rate) {
        // Frequency, bandwidth and approximate effective mass at a saddle. The nylon
        // body's lowest modes use the bridge-impact data already used by the project.
        constexpr float steel[10][3] {{96,11,.082f},{176,24,.098f},{226,23,.091f},{308,36,.061f},
            {389,46,.095f},{481,54,.061f},{623,69,.082f},{817,93,.121f},{1129,126,.144f},{1815,240,.17f}};
        constexpr float nylon[10][3] {{91,8,.071f},{179,20,.068f},{229,13,.103f},{410,15,.080f},
            {482,13,.105f},{515,20,.091f},{728,19,.13f},{1319,77,.16f},{1720,134,.21f},{2440,200,.28f}};
        constexpr float hollow[10][3] {{123,23,.18f},{216,29,.17f},{310,42,.15f},{443,60,.17f},
            {543,65,.22f},{692,67,.29f},{876,96,.32f},{1140,142,.41f},{1410,192,.48f},{2300,250,.55f}};
        constexpr float solid[10][3] {{143,25,.66f},{256,38,.49f},{418,56,.55f},{531,68,.63f},
            {718,83,.52f},{931,106,.65f},{1096,130,.70f},{1432,161,.86f},{1800,203,.82f},{2500,305,.90f}};
        constexpr float radiation[10] {.84f,1.f,.78f,.90f,-.60f,.75f,.51f,-.48f,.39f,.28f};
        constexpr float direction[10] {.02f,-.10f,.17f,.24f,-.32f,.28f,.27f,-.29f,.33f,-.20f};
        const auto& table=body==0 ? steel : (body==1 ? nylon : (body==2 ? solid : hollow));
        constexpr float radiationScale[]{5.0f,5.3f,1.25f,3.5f};
        constexpr float effectiveMassScale[]{2.95f,2.5f,1.f,1.65f};
        steelBody=body==0;
        asymmetricPlate={};
        for(int i=0;i<static_cast<int>(modes.size());++i) {
            const auto bridgeMass=bridge==0 ? 1.f : (bridge==1 ? 1.14f : 1.34f);
            const auto scale=effectiveMassScale[body];
            modes[i].prepare(rate,table[i][0],table[i][1],table[i][2]*bridgeMass*scale,
                radiation[i]*radiationScale[body]*scale,direction[i]);
            if(steelBody && i==3) {
                asymmetricPlate=modes[i];
                asymmetricPlate.radiation/=saddleParticipation(2);
                modes[i]={};
            }
        }
        sourceLow=sourceHigh=0;
        highPole=static_cast<float>(std::exp(-2*pi*410/rate));
        lowPole=static_cast<float>(std::exp(-2*pi*6000/rate));
        direct=body<2 ? .47f : (body==2 ? .10f : .29f);
    }

    float saddleParticipation(int string) const {
        // Approximate the 308 Hz top-plate shape at the six contact positions.
        constexpr float steelPlate[]{.49f,.49f,.44f,.55f,.77f,1.85f};
        return steelBody ? steelPlate[string] : 0.f;
    }

    Result tick(SaddleLoad load,float coupling) {
        float free=0,instantaneous=0;
        for(auto& mode:modes) { free+=mode.predict(); instantaneous+=mode.mobility; }
        const auto plateFree=asymmetricPlate.predict();
        const auto z=load.impedance*coupling;
        const auto cross=load.crossImpedance*coupling;
        const auto plateZ=load.plateImpedance*coupling;
        // Use the same modal displacement at each saddle to project both force and velocity.
        const auto bridgeDiagonal=1.f+z*instantaneous;
        const auto plateToBridge=cross*asymmetricPlate.mobility;
        const auto bridgeToPlate=cross*instantaneous;
        const auto plateDiagonal=1.f+plateZ*asymmetricPlate.mobility;
        const auto drive=load.drive-z*free-cross*plateFree;
        const auto plateDrive=load.plateDrive-cross*free-plateZ*plateFree;
        const auto determinant=bridgeDiagonal*plateDiagonal-plateToBridge*bridgeToPlate;
        const auto force=(plateDiagonal*drive-plateToBridge*plateDrive)/determinant;
        const auto plateForce=(bridgeDiagonal*plateDrive-bridgeToPlate*drive)/determinant;
        Stereo pressure;
        float velocity=0;
        for(auto& mode:modes) {
            const auto p=mode.update(force);
            pressure.left+=p*(1.f+mode.spread);
            pressure.right+=p*(1.f-mode.spread);
            velocity+=mode.freeVelocity+mode.mobility*force;
        }
        const auto platePressure=asymmetricPlate.update(plateForce);
        pressure.left+=platePressure*(1.f+asymmetricPlate.spread);
        pressure.right+=platePressure*(1.f-asymmetricPlate.spread);
        sourceLow=highPole*sourceLow+(1.f-highPole)*force;
        sourceHigh=lowPole*sourceHigh+(1.f-lowPole)*(force-sourceLow);
        pressure.left+=direct*sourceHigh;
        pressure.right+=direct*sourceHigh;
        const auto plateVelocity=plateFree+asymmetricPlate.mobility*plateForce;
        return {velocity*coupling,plateVelocity*coupling,pressure};
    }
private:
    std::array<BodyMode,10> modes;
    BodyMode asymmetricPlate;
    float sourceLow=0,sourceHigh=0,highPole=0,lowPole=0,direct=0;
    bool steelBody=false;
};
}
