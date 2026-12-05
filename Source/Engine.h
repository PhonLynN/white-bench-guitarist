#pragma once

#include <cstdint>
#include "GuitarGeometry.h"
#include "GuitarTransducers.h"
#include "StringContact.h"

namespace sb {
constexpr int count=6;
constexpr std::array<int,count> tuning {40,45,50,55,59,64};
constexpr std::array<float,count> diameters {46,36,26,17,13,10};
constexpr std::array<float,count> stratDiameters {42,32,24,16,11,9};
inline float limit(float x,float a,float b) { return std::clamp(x,a,b); }
constexpr float minSensorPercent=3.f,legacyMaxSensorPercent=55.f,halfCoilSpacing=.0135f;
constexpr int pickupCount=3,disabledPickup=3;
constexpr float maxSensorPercent(int body) {
    return body<2 ? legacyMaxSensorPercent : static_cast<float>(static_cast<int>(
        (1.f-frontGeometry[std::min(body,3)].fingerboardEnd-.027f)*100.f));
}

struct PickupSlot { int type=disabledPickup; float position=.12f,level=0.f; };
enum class StringModel { linear,pickContact,tension,fretContact };
constexpr float nextFretPosition=.9438743f;
struct Settings {
    std::array<Wire,count> wire {};
    float attack=2,decay=160,sustain=.82f,gain=-9;
    float variation=.68f,position=.21f,hardness=.48f,mute=.08f;
    float scale=.648f,coupling=.22f,sensor=.18f,mix=0;
    float naturalMs=210.f,dampMs=45.f,primaryLevel=1.f,velocityCurve=1.58f;
    int playing=0,direction=0,body=0,bridge=0,pickup=0,pickupSelector=0;
    StringModel stringModel=StringModel::pickContact;
    std::array<PickupSlot,pickupCount-1> extraPickups {};
    PickupSlot pickupSlot(int i) const { return i==0 ? PickupSlot{pickup,sensor,primaryLevel} : extraPickups[i-1]; }
    Settings() { for(int i=0;i<count;++i) wire[i]={tuning[i],i<3 ? 1 : 0,diameters[i]}; }
    static Settings stratocaster() {
        Settings p;
        p.body=2; p.bridge=2; p.mix=1; p.coupling=.12f;
        p.sensor=.07f; p.pickupSelector=1;
        p.extraPickups={PickupSlot{0,.15f,1.f},PickupSlot{0,.24f,1.f}};
        p.stringModel=StringModel::fretContact;
        p.attack=0;
        p.sustain=1.f;
        p.mute=0;
        for(int i=0;i<count;++i) p.wire[i].gauge=stratDiameters[i];
        return p;
    }
};

struct Envelope {
    enum Stage { idle,attack,decay,sustain,release,damp };
    Stage stage=idle;
    float value=0,origin=0;
    int samples=0;
    void start() { stage=attack; origin=value; samples=0; }
    void stop(bool manual=false) {
        if(stage==idle || stage==damp || (!manual && stage==release)) return;
        stage=manual ? damp : release; origin=value; samples=0;
    }
    static double releaseGain(double t) {
        constexpr double floor=.01831563888873418;
        return t>=1 ? 0. : (std::exp(-4.*t)-floor)/(1.-floor);
    }
    float tick(const Settings& p,double rate) {
        if(stage==idle) return 0;
        if(stage==sustain) { value+=.003f*(p.sustain-value); return value; }
        const auto length=stage==attack ? p.attack : (stage==decay ? p.decay : (stage==damp ? p.dampMs : p.naturalMs));
        const auto progress=std::min(1.,++samples/std::max(stage>=release ? rate*.0015 : 1.,length*.001*rate));
        if(stage>=release) value=origin*static_cast<float>(releaseGain(progress));
        else {
            const auto destination=stage==attack ? 1.f : p.sustain;
            value=origin+(destination-origin)*static_cast<float>(progress);
        }
        if(progress>=1) { stage=stage==attack ? decay : (stage==decay ? sustain : idle); origin=value; samples=0; }
        return value;
    }
};

struct PickStroke {
    Velocity axis,edgeAxis;
    float position=0,deflection=0,driver=0,speed=0,pressure=0;
    float stiffness=0,damping=0,slipLoad=0,retreat=0,edge=0,wrap=0;
    float sweep=0,edgeTime=0;
    int loading=0,slipping=0,edgeSamples=0;
    unsigned elapsed=0;

    bool active() const { return loading>0 || slipping>0; }
    void start(const TravelingString& wave,const Wire& wire,float at,float depth,float velocity,
               float hardness,float rake,float sign,float rate,bool solidBody,float scale) {
        *this={};
        const auto across=std::sin(rake);
        const auto normal=std::cos(rake);
        // The tilted pick lifts away from the frets in either direction across the strings.
        axis={(solidBody ? -1.f : sign)*normal,sign*across};
        edgeAxis={solidBody ? across : -axis.lateral,sign*normal};
        position=at;
        const auto thickness=.00045f+.00083f*hardness;
        constexpr float lever=.0145f;
        const auto spring=2.1e9f*.009f*thickness*thickness*thickness/(4.f*lever*lever*lever);
        stiffness=spring/std::sqrt(.00034f);
        damping=(wire.wound()?2.8f:2.f)*(1.1f-.40f*hardness);
        const auto distance=wave.physical.length*at;
        const auto span=solidBody ? scale : wave.physical.length;
        const auto tension=solidBody ? FixedString::tuned(wire,scale,hertz(wire.note)).tension
                                     : wave.physical.tension;
        // The hand follows the same path on a given string. The shorter
        // speaking length changes how much of that travel bends the pick.
        slipLoad=static_cast<float>(tension*depth/(distance*(1.-distance/span)));
        const auto bend=std::pow(slipLoad/stiffness,2.f/3.f);
        sweep=solidBody ? depth+bend : 0.f;
        const auto travelTime=.0009f+.0025f*(1.f-velocity)+.0013f*(1.f-hardness);
        speed=(depth+bend)/travelTime;
        const auto recoilTime=.00019f-.00009f*hardness;
        // The end of the contact is set by the bevel crossing; recoil unloads
        // the elastic pick afterwards, independently of the string diameter.
        edgeTime=recoilTime;
        retreat=bend/edgeTime+(solidBody ? .42f : 1.f)*speed;
        wrap=wire.wound() ? static_cast<float>(wire.diameter()*.26) : 0.f;
        loading=std::max(1,static_cast<int>(rate*.008));
        const auto edgeLimit=solidBody ? .00012f+1.8f*edgeTime : .0006f;
        edgeSamples=std::max(1,static_cast<int>(rate*edgeLimit));
    }

    void tick(TravelingString& wave,float rate) {
        const auto point=wave.contactAt(position);
        const auto velocity=point.freeVelocity;
        const auto along=axis.normal*velocity.normal+axis.lateral*velocity.lateral;
        const bool onBevel=slipping>0;
        const auto drive=onBevel ? -retreat : speed*std::min(1.f,++elapsed/(.00022f*rate));
        driver+=drive/rate;
        const auto mobility=.5f*point.mobility;
        pressure=contactForce(driver-deflection-along/rate,drive-along,stiffness,damping,mobility/rate,mobility);
        if(slipping) {
            edge+=retreat/rate;
            if(--slipping==0 || pressure<=0.f) { pressure=0; slipping=0; }
        } else {
            const auto clearedEdge=sweep>0.f ? driver>=sweep : pressure>=slipLoad;
            if(--loading==0 || clearedEdge) {
                loading=0;
                slipping=edgeSamples;
                if(sweep>0.f) {
                    const auto nextDeflection=deflection+(along+mobility*pressure)/rate;
                    retreat=std::max(0.f,driver-nextDeflection)/edgeTime+.42f*speed;
                }
            }
        }
        deflection+=(along+mobility*pressure)/rate;
        const auto tangential=velocity.normal*edgeAxis.normal+velocity.lateral*edgeAxis.lateral;
        // The bevel sweeps past the string as the pick unloads. The force
        // sticks when it can match that motion and slides at the Coulomb limit.
        const auto surfaceSpeed=onBevel ? speed+.35f*retreat : 0.f;
        const auto roughness=wrap>0.f ? .76f+.24f*std::cos(static_cast<float>(2*pi)*edge/wrap) : 1.f;
        const auto shear=sweep>0.f ? frictionForce(surfaceSpeed-tangential,mobility,pressure,.24f)
            : (edge>0.f ? pressure*(wrap>0.f?.27f:.12f)*roughness : 0.f);
        wave.applyForce(point,axis*pressure+edgeAxis*shear);
    }
};

struct Finger { int note=-1,channel=0; float velocity=0; };
struct FretContact {
    float position=0,clearance=0,displacement=0;
};
struct String {
    TravelingString wave;
    Envelope amp;
    PickStroke pick;
    std::array<Finger,32> fingers{};
    std::array<float,pickupCount> pickupPosition{};
    std::array<FretContact,24> frets{};
    int held=0,note=-1,repeats=0,sustainedChannel=-1,tailChannel=-1;
    int stretchCountdown=0,fretCount=0;
    bool touchMuted=false;
    float mutePosition=0.f;
    float length=0,tensionShift=0,fretForce=0,axialRatio=0,magneticSensitivity=1.f;
    float registerGain=1.f,targetRegisterGain=1.f;

    int top() const { return held ? fingers[held-1].note : -1; }
    int soundingChannel() const { return tailChannel>=0 ? tailChannel : (held ? fingers[held-1].channel : sustainedChannel); }
    void clearFretMotion() {
        for(auto& fret:frets) fret.displacement=0;
        fretForce=0;
    }
    void clearMotion() {
        wave.clear(); pick={}; stretchCountdown=0; tensionShift=0;
        clearFretMotion();
    }
    void clear() {
        clearMotion();
        amp={}; note=sustainedChannel=tailChannel=-1; held=repeats=0;
        touchMuted=false;
    }
    void tune(const Settings& p,int id,int target,float bend,bool retarget) {
        const auto& wire=p.wire[id];
        const auto stoppedNote=touchMuted ? wire.note : target;
        targetRegisterGain=p.body==2 && !wire.nylon() ? stratRegisterGain(stoppedNote) : 1.f;
        if(note<0 || amp.stage==Envelope::idle) registerGain=targetRegisterGain;
        note=target;
        length=p.scale*std::exp2((wire.note-stoppedNote)/12.f);
        wave.tune(wire,length,static_cast<float>(hertz(stoppedNote)*std::exp2(bend/12.f)),p.mute,retarget,p.body==2);
        axialRatio=static_cast<float>(wire.axialRigidity()/wave.physical.tension);
        const auto fret=stoppedNote-wire.note;
        mutePosition=std::exp2(-static_cast<float>(std::max(5,target-wire.note))/12.f);
        const auto previousCount=fretCount;
        fretCount=std::clamp(frontGeometry[p.body].frets-fret,0,static_cast<int>(frets.size()));
        if(retarget || previousCount!=fretCount) clearFretMotion();
        auto firstClearance=wire.nylon() ? .00044f : .00027f;
        if(p.body==2 && fret==0) firstClearance=.00030f+.18f*static_cast<float>(wire.diameter());
        // Fret crowns lie below the line from the stopped fret to the saddle.
        // The nominal first-fret gap sets the slope until action is measured.
        const auto action=firstClearance/(1.f-nextFretPosition);
        float position=nextFretPosition;
        for(int i=0;i<fretCount;++i) {
            frets[i].position=position;
            frets[i].clearance=action*(1.f-position);
            position*=nextFretPosition;
        }
        magneticSensitivity=p.body==2 ? stratMagneticSensitivity(wire,id) : (wire.nylon() ? .035f : 1.f);
        for(int i=0;i<pickupCount;++i) {
            const auto targetPosition=p.pickupSlot(i).position;
            if(pickupPosition[i]==0.f) pickupPosition[i]=targetPosition;
        }
    }
    void excite(const Settings& p,int id,float velocity,int direction,bool vary,float rate) {
        const auto stroke=repeats++;
        const bool up=direction==2 || (direction==0 && (stroke&1));
        const float sign=up ? -1.f : 1.f;
        const auto variation=vary ? p.variation : 0.f;
        const auto solidBody=p.body==2;
        const auto directionalOffset=solidBody ? .003f : .011f;
        const auto fretGap=static_cast<float>(.008f+.5*p.wire[id].diameter());
        const auto reach=solidBody && fretCount>0 ? std::min(.93f,nextFretPosition-fretGap/length) : .93f;
        const auto position=limit((p.position+variation*(.024f*std::sin(stroke*1.33f)+sign*directionalOffset))*p.scale/length,.025f,reach);
        const auto hardness=limit(p.hardness+.14f*(velocity-.5f)+variation*.17f*std::sin(stroke*1.97f),0.f,1.f);
        const auto rake=.29f+sign*(solidBody ? .04f : .16f)+variation*.10f*std::sin(stroke*2.11f);
        const auto depth=(.000024f+.00165f*std::pow(velocity,p.velocityCurve))*(1.f+variation*.11f*std::sin(stroke*2.39f+.2f));
        if(p.stringModel>=StringModel::pickContact) {
            pick.start(wave,p.wire[id],position,depth,velocity,hardness,rake,sign,rate,solidBody,p.scale);
        } else {
            pick={};
            const auto width=(.011f-.0075f*hardness)*(1.15f-.30f*velocity)/length;
            const auto normal=(solidBody ? -1.f : sign)*std::cos(rake);
            wave.pluck(position,{depth*normal,depth*sign*std::sin(rake)},width);
            for(int i=0;i<fretCount;++i) {
                auto& fret=frets[i];
                const auto height=fret.position<position ? fret.position/position : (1.f-fret.position)/(1.f-position);
                fret.displacement+=depth*normal*height;
            }
        }
    }
    void fingerTransition(bool hammer,float velocity) {
        pick={};
        constexpr float contact=.917f;
        const auto depth=(hammer ? .00023f : -.00030f)*velocity;
        wave.pluck(contact,{depth,.26f*depth},.024f);
        clearFretMotion();
    }
    void update(const Settings& p,float rate) {
        if(p.stringModel>=StringModel::tension) {
            if(--stretchCountdown<=0) {
                stretchCountdown=24;
                tensionShift=std::sqrt(1.f+std::min(.11f,axialRatio*wave.stretch()))-1.f;
            }
        } else tensionShift=0;
        wave.updateDelay(tensionShift);
        if(pick.active()) pick.tick(wave,rate);
        if(touchMuted) {
            // The relaxed hand rests on the full string. A pair of compliant
            // skin contacts absorbs both polarizations without stopping at a fret.
            for(const auto offset:{-.014f,.014f}) {
                const auto point=wave.contactAt(mutePosition+offset/length);
                constexpr float resistance=2.5f;
                const auto force=point.freeVelocity*(-resistance/(1.f+.5f*resistance*point.mobility));
                wave.applyForce(point,force);
            }
        }
        fretForce=0;
        if(p.stringModel<StringModel::fretContact) return;
        const auto step=1.f/rate;
        for(int i=0;i<fretCount;++i) {
            auto& fret=frets[i];
            // Reading each port after the previous reaction couples contacts
            // whose interpolation stencils overlap on a short speaking length.
            const auto point=wave.contactAt(fret.position);
            const auto normal=point.freeVelocity.normal;
            const auto mobility=.5f*point.mobility;
            fret.displacement*=1.f-21.f*step;
            const auto force=contactForce(fret.displacement+normal*step-fret.clearance,
                                          normal,2.0e6f,38.f,mobility*step,mobility);
            fret.displacement+=(normal-force*mobility)*step;
            if(force>0) {
                fretForce=std::max(fretForce,force);
                const auto friction=frictionForce(-point.freeVelocity.lateral,mobility,force,.18f);
                wave.applyForce(point,{-force,friction});
            }
        }
    }
};

enum class KeyArticulation { damp=2,legato,pick,alternating,down,up,count };

class Engine {
public:
    Settings settings;
    std::array<String,count> voice{};
    int last=-1;

    void prepare(double sampleRate) {
        rate=static_cast<float>(sampleRate);
        for(auto& string:voice) string.wave.prepare(sampleRate);
        dcPole=static_cast<float>(std::exp(-2*pi*28/sampleRate));
        pickupSlew=static_cast<float>(1.-std::exp(-1./(.005*sampleRate)));
        clear();
    }
    void clear() {
        bend={}; pedal={}; touchMute={}; switches={}; last=-1; inputMemory=outputMemory={};
        for(auto& v:voice) { v.clear(); v.pickupPosition={}; }
        body.prepare(settings.body,settings.bridge,rate);
        for(int i=0;i<pickupCount;++i) coils[i].prepare(settings.pickupSlot(i).type,rate);
        prepareStratCircuits();
        resetSelectorGains();
    }
    void configure(Settings next) {
        next.body=std::clamp(next.body,0,3);
        next.pickupSelector=next.body==2 ? std::clamp(next.pickupSelector,0,5) : 0;
        next.sensor=limit(next.sensor,.01f*minSensorPercent,.01f*maxSensorPercent(next.body));
        for(auto& slot:next.extraPickups) slot.position=limit(slot.position,.01f*minSensorPercent,.01f*maxSensorPercent(next.body));
        const auto old=settings; settings=next;
        if(old.gain!=next.gain) outputGain=std::pow(10.f,next.gain*.05f);
        if(old.body!=next.body || old.bridge!=next.bridge) body.prepare(next.body,next.bridge,rate);
        bool pickupTypesChanged=false;
        for(int j=0;j<pickupCount;++j) if(old.pickupSlot(j).type!=next.pickupSlot(j).type) {
            coils[j].prepare(next.pickupSlot(j).type,rate);
            pickupTypesChanged=true;
        }
        if(pickupTypesChanged) prepareStratCircuits();
        if(old.body!=next.body) resetSelectorGains();
        for(int i=0;i<count;++i) {
            auto& v=voice[i];
            const auto a=old.wire[i], b=next.wire[i];
            if(v.note<0 || a.note!=b.note) {
                v.clear();
                tune(i,b.note,true);
            } else if(a.gauge!=b.gauge || a.material!=b.material || old.scale!=next.scale || old.mute!=next.mute || old.body!=next.body) {
                tune(i,v.note,old.scale!=next.scale);
            }
            if(old.stringModel!=next.stringModel) {
                v.clearFretMotion();
                if(next.stringModel==StringModel::linear) v.pick={};
            }
        }
    }
    bool playable(int i,int note) const { return i>=0 && i<count && note>=settings.wire[i].note && note<=settings.wire[i].note+24; }
    int on(int note,float velocity,int channel=0,int forced=-1,bool vary=true) {
        if(channel<0 || channel>=static_cast<int>(bend.size())) return -1;
        const auto i=forced>=0 ? forced : assign(note,channel);
        if(!playable(i,note)) return -1;
        auto& v=voice[i];
        const auto previous=v.top();
        const auto mode=playingOn(channel);
        const bool expiry=v.amp.stage>=Envelope::release;
        const bool muteChanged=v.touchMuted!=touchMute[channel];
        const bool legato=previous>=0 && v.soundingChannel()==channel && !expiry && previous!=note &&
                          mode==0 && !touchMute[channel] && !muteChanged;
        if(expiry) v.wave.attenuate(v.amp.value);
        v.sustainedChannel=v.tailChannel=-1;
        if(v.held==static_cast<int>(v.fingers.size())) {
            std::move(v.fingers.begin()+1,v.fingers.end(),v.fingers.begin()); --v.held;
        }
        v.fingers[v.held++]={note,channel,velocity};
        v.touchMuted=touchMute[channel];
        if(v.note!=note || muteChanged) tune(i,note,true);
        else if(std::abs(v.wave.frequency-hertz(v.touchMuted ? settings.wire[i].note : note)*std::exp2(bend[channel]/12.f))>.001)
            tune(i,note,false);
        velocity=limit(velocity,.01f,1.f);
        if(legato) v.fingerTransition(note>previous,velocity);
        else { v.excite(settings,i,velocity,directionOn(channel),vary,rate); v.amp.start(); }
        last=i;
        return i;
    }
    void off(int note,int channel=0,int forced=-1) {
        for(int i=0;i<count;++i) {
            if(forced>=0 && i!=forced) continue;
            auto& v=voice[i];
            const auto first=v.fingers.begin(), end=first+v.held;
            const auto finger=std::find_if(first,end,[=](const Finger& f){return f.note==note && f.channel==channel;});
            if(finger==end) continue;
            const bool latest=finger+1==end;
            const auto velocity=finger->velocity;
            std::move(finger+1,end,finger); --v.held;
            if(!latest || v.amp.stage>=Envelope::release || v.amp.stage==Envelope::idle) return;
            if(!v.held) {
                if(pedal[channel]) v.sustainedChannel=channel;
                else finish(v,channel,false);
            } else if(v.top()!=note) {
                tune(i,v.top(),true);
                const auto next=v.soundingChannel();
                if(v.touchMuted) v.pick={};
                else if(playingOn(next)==0) v.fingerTransition(false,.72f*velocity);
                else v.excite(settings,i,.72f*velocity,directionOn(next),true,rate);
            }
            return;
        }
    }
    void pitchBend(int channel,float semitones) {
        if(channel<0 || channel>=static_cast<int>(bend.size())) return;
        bend[channel]=limit(semitones,-12.f,12.f);
        for(int i=0;i<count;++i) if(voice[i].soundingChannel()==channel) tune(i,voice[i].note,false);
    }
    void sustainPedal(int channel,bool down) {
        if(channel<0 || channel>=static_cast<int>(pedal.size())) return;
        pedal[channel]=down;
        if(!down) for(auto& v:voice) if(v.sustainedChannel==channel) finish(v,channel,false);
    }
    void setTouchMute(int channel,bool down) {
        if(channel>=0 && channel<static_cast<int>(touchMute.size())) touchMute[channel]=down;
    }
    void keySwitch(int channel,KeyArticulation action) {
        if(channel<0 || channel>=static_cast<int>(switches.size())) return;
        auto& mode=switches[channel];
        switch(action) {
            case KeyArticulation::damp: endChannel(channel,true); break;
            case KeyArticulation::legato: mode.playing=0; break;
            case KeyArticulation::pick: mode.playing=1; break;
            case KeyArticulation::alternating: mode.direction=0; break;
            case KeyArticulation::down: mode.direction=1; break;
            case KeyArticulation::up: mode.direction=2; break;
            default: break;
        }
    }
    void releaseChannel(int channel) {
        if(channel<0 || channel>=static_cast<int>(pedal.size())) return;
        pedal[channel]=false;
        touchMute[channel]=false;
        endChannel(channel,false);
    }
    void releaseAll() {
        pedal={}; touchMute={}; switches={};
        for(auto& v:voice) {
            v.held=0;
            v.sustainedChannel=v.tailChannel=-1;
            v.amp.stop(true);
        }
    }

    float tick() { return tickStereo().mid(); }
    Stereo tickStereo() {
        std::array<Velocity,count> incident{};
        std::array<float,count> bridgeContact{};
        std::array<float,count> plateParticipation{};
        std::array<float,count> saddleDrive{};
        std::array<float,pickupCount> magnetic{};
        std::array<PickupSlot,pickupCount> slots{};
        GuitarBody::SaddleLoad saddleLoad;
        float piezo=0, mixWeight=0;
        constexpr float lateralBridge=.21f;
        for(int j=0;j<pickupCount;++j) {
            slots[j]=settings.pickupSlot(j);
            if(slots[j].type<disabledPickup) mixWeight+=slots[j].level;
        }
        const auto mix=mixWeight>0.f ? settings.mix : 0.f;
        for(int i=0;i<count;++i) {
            auto& v=voice[i];
            if(v.note<0) continue;
            const auto ending=v.amp.stage>=Envelope::release;
            const auto envelope=v.amp.tick(settings,rate);
            if(ending && v.amp.stage==Envelope::idle) { v.tailChannel=-1; v.clearMotion(); }
            const auto gate=v.amp.stage==Envelope::idle ? 1.f : envelope;
            v.registerGain+=pickupSlew*(v.targetRegisterGain-v.registerGain);
            bridgeContact[i]=std::sqrt(gate);
            v.update(settings,rate);
            incident[i]=v.wave.incidentAtBridge();
            const auto z=v.wave.impedance;
            saddleDrive[i]=2.f*z*(incident[i].normal+lateralBridge*incident[i].lateral);
            plateParticipation[i]=body.saddleParticipation(i);
            saddleLoad.add(saddleDrive[i]*bridgeContact[i],z*(1.f+lateralBridge*lateralBridge)*gate,plateParticipation[i]);
            for(int j=0;j<pickupCount;++j) {
                const auto slot=slots[j];
                v.pickupPosition[j]+=pickupSlew*(slot.position-v.pickupPosition[j]);
                if(slot.type>=2 || slot.level==0) continue;
                const auto angleOffset=settings.body==2 && j==0 && slot.type==0 ? .017f*(.5f-i/5.f) : 0.f;
                const auto center=v.pickupPosition[j]+angleOffset;
                const auto signal=[&](float location) {
                    const auto relative=limit(location*settings.scale/v.length,.009f,.98f);
                    const auto observe=[&](float offset) { return v.wave.at(limit(relative+offset,.006f,.98f)); };
                    const bool stratCoil=settings.body==2 && slot.type==0;
                    const auto gap=stratPoleGap(i);
                    const auto radius=(stratCoil ? gap+.0018f : .0034f)/v.length;
                    auto vel=observe(0.f)*.5f+(observe(-radius)+observe(radius))*.25f;
                    // Approximate the tails of a single pole's spatial sensitivity.
                    if(stratCoil) vel=vel*.80f+(observe(-4.f*radius)+observe(4.f*radius))*.10f;
                    return vel.normal+.11f*vel.lateral;
                };
                const auto detector=slot.type==1 ? .5f*(signal(center-halfCoilSpacing)+signal(center+halfCoilSpacing)) : signal(center);
                magnetic[j]+=detector*gate*v.magneticSensitivity*v.registerGain;
            }
        }
        const auto response=body.tick(saddleLoad,settings.coupling);
        for(int i=0;i<count;++i) if(voice[i].note>=0) {
            const auto velocity=(response.bridgeVelocity+plateParticipation[i]*response.plateVelocity)*bridgeContact[i];
            const auto reaction=saddleDrive[i]-voice[i].wave.impedance*(1.f+lateralBridge*lateralBridge)*velocity;
            piezo+=reaction*bridgeContact[i]*bridgeContact[i];
            voice[i].wave.advance(incident[i],{velocity,lateralBridge*velocity});
        }
        // The mix blends outputs and does not stop the current in the coils.
        const auto pickup=mix*pickupOutput(slots,magnetic,piezo,mixWeight);
        const Velocity input{(1.f-mix)*response.sound.left+pickup,(1.f-mix)*response.sound.right+pickup};
        const auto y=input-inputMemory+outputMemory*dcPole;
        inputMemory=input;
        outputMemory=y;
        return {y.normal*outputGain,y.lateral*outputGain};
    }
private:
    float rate=48000,dcPole=.996f,pickupSlew=.0042f,outputGain=.3548134f;
    struct SwitchState { int playing=-1,direction=-1; };
    std::array<float,18> bend{};
    std::array<bool,18> pedal{};
    std::array<bool,18> touchMute{};
    std::array<SwitchState,18> switches{};
    std::array<PickupCircuit,pickupCount> coils{};
    std::array<StratPickupCircuit,5> stratCircuits{};
    std::array<float,6> selectorGains{};
    GuitarBody body;
    Velocity inputMemory{},outputMemory{};

    void prepareStratCircuits() {
        std::array<int,pickupCount> types;
        for(int j=0;j<pickupCount;++j) types[j]=settings.pickupSlot(j).type;
        for(int j=0;j<5;++j) stratCircuits[j].prepare(rate,pickupSelectorMasks[j+1],types);
    }
    void resetSelectorGains() {
        selectorGains={};
        selectorGains[settings.pickupSelector]=1.f;
    }
    float pickupOutput(const std::array<PickupSlot,pickupCount>& slots,
                       const std::array<float,pickupCount>& magnetic,float piezo,float mixWeight) {
        std::array<float,pickupCount> emf{};
        float custom=0;
        for(int j=0;j<pickupCount;++j) {
            if(slots[j].type>=disabledPickup) continue;
            emf[j]=.46f*magnetic[j]*slots[j].level;
            const auto source=slots[j].type==2 ? .49f*piezo*slots[j].level : emf[j];
            custom+=coils[j].tick(source);
        }
        custom/=std::max(1.f,mixWeight);
        if(settings.body!=2) return custom;
        selectorGains[0]+=pickupSlew*((settings.pickupSelector==0 ? 1.f : 0.f)-selectorGains[0]);
        auto mixed=custom*selectorGains[0];
        for(int position=1;position<=5;++position) {
            auto direct=stratCircuits[position-1].tick(emf);
            for(int slot=0;slot<pickupCount;++slot) if(slots[slot].type==2 && selectorConnects(position,slot))
                direct+=.49f*piezo*slots[slot].level;
            auto& gain=selectorGains[position];
            gain+=pickupSlew*((settings.pickupSelector==position ? 1.f : 0.f)-gain);
            mixed+=direct*gain;
        }
        return mixed;
    }

    int playingOn(int ch) const { return switches[ch].playing<0 ? settings.playing : switches[ch].playing; }
    int directionOn(int ch) const { return switches[ch].direction<0 ? settings.direction : switches[ch].direction; }
    void tune(int i,int note,bool retarget) {
        auto& v=voice[i];
        const auto channel=v.soundingChannel();
        v.tune(settings,i,note,channel>=0 ? bend[channel] : 0.f,retarget);
    }
    static void finish(String& v,int channel,bool damp) {
        if(v.amp.stage==Envelope::idle) return;
        v.sustainedChannel=-1;
        v.tailChannel=channel;
        v.amp.stop(damp);
    }
    void endChannel(int channel,bool damp) {
        for(int i=0;i<count;++i) {
            auto& v=voice[i];
            const auto owner=v.soundingChannel();
            const auto end=v.fingers.begin()+v.held;
            v.held=static_cast<int>(std::remove_if(v.fingers.begin(),end,[=](const Finger& f){return f.channel==channel;})-v.fingers.begin());
            if(owner!=channel) continue;
            if(v.held && !damp) tune(i,v.top(),true);
            else finish(v,channel,damp);
        }
    }
    int assign(int note,int channel) const {
        int choice=-1;
        float lowest=1000.f;
        for(int i=0;i<count;++i) {
            if(!playable(i,note)) continue;
            const auto& v=voice[i];
            if(v.held && v.top()==note && v.soundingChannel()==channel) return i;
            const auto fret=static_cast<float>(note-settings.wire[i].note);
            auto cost=.68f*fret+(last<0 ? 0.f : .6f*std::abs(i-last));
            if(v.held) {
                const auto interval=std::abs(note-v.top());
                cost+=!touchMute[channel] && v.soundingChannel()==channel && i==last && playingOn(channel)==0 && interval<=4
                    ? -8.f+.45f*interval : 28.f;
            } else if(v.sustainedChannel>=0) cost+=v.note==note ? -2.f : 7.f;
            if(cost<lowest) { lowest=cost; choice=i; }
        }
        return choice;
    }
};
}
