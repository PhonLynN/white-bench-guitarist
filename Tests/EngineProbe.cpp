
#include "Engine.h"
#include "PerformanceIndicators.h"
#include <complex>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Data=std::vector<float>;
void check(bool ok,const char* context) { if(!ok) throw std::runtime_error(context); }
float render(sb::Engine& engine,int n,Data* output=nullptr) {
    float peak=0;
    for(int i=0;i<n;++i) {
        const auto sample=engine.tick();
        check(std::isfinite(sample),"Non-finite sample");
        peak=std::max(peak,std::abs(sample));
        if(output) output->push_back(sample);
    }
    return peak;
}
double spectrum(const Data& samples,std::size_t pos) {
    double count=0,value=0;
    for(int band=2;band<=115;++band) {
        double a=0,b=0;
        for(int k=0;k<1024;++k) {
            const auto t=2*sb::pi*k/1024.0;
            const auto x=samples[pos+static_cast<std::size_t>(k)]*(.5-.5*std::cos(t));
            a+=x*std::cos(t*band);b+=x*std::sin(t*band);
        }
        const auto m=std::sqrt(a*a+b*b);
        value+=band*m;count+=m;
    }
    return 48000.0/1024.0*value/std::max(1e-12,count);
}
double distance(const Data& a,const Data& b,std::size_t time=0) {
    double xy=0,xx=0,yy=0;
    for(std::size_t i=0;i<1024;++i) {
        const auto x=a.at(i+time), y=b.at(i+time);
        xx+=x*x;yy+=y*y;xy+=x*y;
    }
    return 1.0-std::abs(xy)/std::sqrt(xx*yy);
}
Data repeats(bool oneStroke,sb::Settings p) {
    sb::Engine e; e.prepare(48000); e.configure(p);
    Data data;
    for(int attempt=0;attempt<8;++attempt) {
        if(oneStroke) {e.clear();e.configure(p);}
        check(e.on(50,.78f,0,-1,!oneStroke)==2,"Repeated note moved strings");
        check(render(e,4100,&data)>.015f,"Repeated note silent");
        e.off(50);render(e,2500,&data);
    }
    return data;
}
void writeWave(const char* file,const Data& samples,bool floatingPoint=false,int rate=48000) {
    std::ofstream f(file,std::ios::binary);
    auto number=[&](std::uint32_t n,int width){for(int j=0;j<width;++j) f.put(static_cast<char>((n>>(8*j))&0xff));};
    const int width=floatingPoint ? 4 : 2;
    auto bytes=static_cast<std::uint32_t>(samples.size()*width);
    f.write("RIFF",4);number(bytes+36,4);f.write("WAVEfmt ",8);number(16,4);
    number(floatingPoint ? 3 : 1,2);number(1,2);number(rate,4);number(rate*width,4);number(width,2);number(8*width,2);
    f.write("data",4);number(bytes,4);
    for(const auto y:samples) {
        if(floatingPoint) {
            std::uint32_t bits;
            std::memcpy(&bits,&y,sizeof(bits));
            number(bits,4);
        } else {
            number(static_cast<std::uint16_t>(static_cast<std::int16_t>(std::clamp(y,-1.f,1.f)*32750)),2);
        }
    }
}
void renderOpenStrings(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    for(const bool electric : {false,true}) {
        sb::Settings settings;
        settings.mute=0;
        settings.variation=0;
        settings.direction=1;
        settings.attack=0;
        settings.decay=0;
        settings.sustain=1;
        if(electric) {
            settings.body=2;
            settings.bridge=1;
            settings.mix=1;
            settings.sensor=.10f;
        }
        for(int i=0;i<sb::count;++i) {
            sb::Engine engine;
            engine.prepare(48000);
            engine.configure(settings);
            const auto note=sb::tuning[i];
            engine.on(note,.78f,0,i,false);
            Data output;
            render(engine,144000,&output);
            const auto path=folder/((electric?"di-":"steel-")+std::to_string(note)+".wav");
            writeWave(path.string().c_str(),output);
        }
        sb::Engine engine;
        engine.prepare(48000);
        settings.attack=2;
        settings.decay=160;
        settings.sustain=.82f;
        settings.mute=.08f;
        engine.configure(settings);
        engine.on(51,.78f,0,2,false);
        Data output;
        render(engine,144000,&output);
        const auto path=folder/((electric?"di-":"steel-")+std::to_string(51)+".wav");
        writeWave(path.string().c_str(),output);
    }
}
void testLegato(double sr) {
    sb::Engine e; e.prepare(sr);
    sb::Settings p;p.body=2;p.mix=1;p.direction = 0;
    e.configure(p);
    check(e.on(45,.74f,0,0)==0,"First pluck");
    check(render(e,static_cast<int>(.065*sr))>.015f,"First pluck silent");
    const auto picks=e.voice[0].repeats;
    const auto heldEnvelope=e.voice[0].amp.value;
    check(e.on(47,.61f,0,0)==0 && e.voice[0].top()==47,"Hammer-on fret");
    check(e.voice[0].repeats==picks,"Hammer-on re-picked");
    check(e.voice[0].amp.value==heldEnvelope,"Hammer-on restarted envelope");
    check(render(e,static_cast<int>(.027*sr))>.008f,"Hammer-on gap");
    e.off(47,0,0);
    check(e.voice[0].top()==45 && e.voice[0].repeats==picks,"Pull-off did not return to lower finger");
    check(render(e,static_cast<int>(.026*sr))>.008f,"Pull-off gap");
    const auto preRelease=e.voice[0].amp.value;
    e.off(45,0,0);
    e.tick();
    check(e.voice[0].amp.value>.98f*preRelease,"Release collapses on first sample");
    render(e,static_cast<int>(.26*sr));
    check(e.voice[0].amp.value==0.f,"Release does not complete");
}
void testPickupPosition() {
    sb::Engine engine;
    sb::Settings settings;
    settings.body=2;
    settings.mix=1;
    engine.prepare(48000);
    engine.configure(settings);
    check(engine.on(50,.78f,0,2)==2,"Pickup test could not pluck D3");
    render(engine,3200);
    const auto previous=engine.voice[2].wave.at(.23f);
    settings.sensor=.41f;
    engine.configure(settings);
    check(std::abs(engine.settings.sensor-.24f)<.00001f,"Solid-body pickup crossed its travel limit");
    const auto& string=engine.voice[2];
    const auto moved=string.wave.at(.23f);
    check(string.top()==50 && moved.normal==previous.normal && moved.lateral==previous.lateral,
          "Moving the pickup restarted the string");
    render(engine,1800);
    check(std::abs(string.pickupPosition[0]-.24f)<.001f,"Pickup did not reach the target position");
    settings.body=3;
    settings.pickup=1;
    engine.configure(settings);
    check(std::abs(engine.settings.sensor-.23f)<.00001f,"Hollow-body pickup crossed its travel limit");
    for(int body : {2,3}) {
        const auto front=1.f-sb::maxSensorPercent(body)*.01f-sb::halfCoilSpacing-.012f;
        const auto rear=1.f-sb::minSensorPercent*.01f+sb::halfCoilSpacing+.012f;
        check(front>sb::frontGeometry[body].fingerboardEnd && rear<1.f,"Coils must stay between fingerboard and saddle");
    }
}
void testSustainPedal() {
    sb::Engine engine; engine.prepare(48000);
    const auto advance=[&](int n) { for(int i=0;i<n;++i) engine.tick(); };
    sb::Settings settings; settings.body=2; settings.mix=1; settings.naturalMs=40;
    engine.configure(settings);
    engine.sustainPedal(0,true);
    engine.on(45,.8f,0,0);
    engine.on(50,.8f,1,2);
    advance(2400);
    engine.off(45,0,0);
    engine.off(50,1,2);
    check(engine.voice[0].held==0 && engine.voice[0].sustainedChannel==0,"Pedal created a held finger");
    advance(4800);
    check(engine.voice[0].amp.value>.7f && engine.voice[2].amp.value==0.f,"Pedal leaked across MIDI channels");
    const auto picks=engine.voice[0].repeats;
    engine.on(46,.8f,0,0);
    check(engine.voice[0].repeats==picks+1,"New note over sustained string was treated as legato");
    engine.off(46,0,0);
    engine.sustainPedal(0,false);
    check(engine.voice[0].amp.stage==sb::Envelope::release,"Pedal up did not enter release");
    advance(2400);
    check(engine.voice[0].amp.value==0.f,"Pedal release hung");
    engine.sustainPedal(0,true);
    engine.on(45,.8f,0,0);
    advance(2400);
    engine.off(45,0,0);
    engine.keySwitch(0,sb::KeyArticulation::damp);
    check(engine.voice[0].amp.stage==sb::Envelope::damp && engine.voice[0].sustainedChannel<0,
          "Manual damp did not stop a pedal-held string");
    engine.on(45,.8f,0,0);
    engine.off(45,0,0);
    check(engine.voice[0].sustainedChannel==0,"Manual damp changed the position of the sustain pedal");
    engine.sustainPedal(0,true);
    engine.on(45,.8f,0,0);
    engine.releaseAll();
    engine.on(45,.8f,0,0);
    engine.off(45,0,0);
    check(engine.voice[0].sustainedChannel<0,"Panic left the pedal down");
}
void testArticulationsAndPickups() {
    sb::Engine engine; engine.prepare(48000);
    sb::Settings p; p.body=2; p.mix=1.f; p.naturalMs=350; p.dampMs=24;
    p.extraPickups[0]={0,.07f,.6f};
    p.extraPickups[1]={1,.21f,.4f};
    engine.configure(p);
    engine.on(50,.8f,0,2,false);
    render(engine,1800);
    const auto& positions=engine.voice[2].pickupPosition;
    const auto first=positions[0];
    check(first!=positions[1] && first!=positions[2],"Pickup slots share the same position");
    p.extraPickups[1].position=.09f;
    const auto oldThird=positions[2];
    engine.configure(p);
    render(engine,1800);
    check(positions[0]==first && positions[2]!=oldThird,"Moving one pickup changed the wrong slot");
    engine.off(50,0,2);
    const auto advance=[&](int n){for(int i=0;i<n;++i) engine.tick();};
    engine.keySwitch(0,sb::KeyArticulation::up);
    p.stringModel=sb::StringModel::pickContact;
    engine.configure(p);
    engine.on(50,.8f,0,2);
    check(engine.voice[2].pick.axis.lateral<0.f,"Upstroke keyswitch was ignored");
    advance(3000);
    engine.off(50,0,2);
    check(engine.voice[2].tailChannel==0 && engine.voice[2].amp.stage==sb::Envelope::release,"Note-off must start natural release");
    advance(1440);
    check(engine.voice[2].amp.value>0.f,"Manual time shortened natural release");
    engine.keySwitch(0,sb::KeyArticulation::damp);
    check(engine.voice[2].amp.stage==sb::Envelope::damp,"Manual damp did not override natural release");
    advance(960);
    check(engine.voice[2].amp.value>0.f,"Manual damp ended before its configured length");
    advance(241);
    check(engine.voice[2].amp.value==0.f,"Manual damp lasted beyond its configured length");
    engine.on(51,.8f,0,2);
    engine.on(55,.8f,1,3);
    advance(3000);
    engine.keySwitch(0,sb::KeyArticulation::damp);
    check(engine.voice[2].amp.stage==sb::Envelope::damp && engine.voice[2].held==0,"Manual damp ignored a held note");
    check(engine.voice[3].amp.stage<sb::Envelope::release,"Keyswitch changed another channel");
    engine.off(51,0,2);
    advance(1200);
    engine.on(51,.8f,0,2);
    advance(3000);
    engine.off(51,0,2);
    check(engine.voice[2].amp.stage==sb::Envelope::release,"Manual damp latched onto the next note");
    advance(16799);
    check(engine.voice[2].amp.value>0.f,"Natural release ended too early");
    advance(2);
    check(engine.voice[2].amp.value==0.f,"Natural release ended too late");
}
void testPickContact(double rate) {
    check(sb::contactForce(-.001f,2.f,100000.f,2.f,0.f,0.f)==0.f,"Open contact pulled the string");
    const auto reference=sb::contactForce(.0005f,0.f,100000.f,2.f,0.f,0.f);
    const auto doubled=sb::contactForce(.001f,0.f,100000.f,2.f,0.f,0.f);
    check(std::abs(doubled/reference-std::sqrt(8.f))<.01f,"Contact stiffness must grow with compression");
    const auto resisted=sb::contactForce(.0005f,0.f,100000.f,2.f,.00005f,0.f);
    check(resisted>0 && resisted<reference,"String reaction did not change the contact force");
    check(sb::frictionForce(.1f,.5f,2.f,.25f)==.2f &&
          sb::frictionForce(-2.f,.5f,2.f,.25f)==-.5f &&
          sb::frictionForce(2.f,.5f,0.f,.25f)==0.f,
          "Friction must stick below the limit, slip above it and vanish on separation");
    for(int body : {0,1,2,3}) for(float velocity : {.2f,.8f,1.f}) {
        sb::Engine engine; engine.prepare(rate);
        sb::Settings settings; settings.body=body; settings.mix=body>=2?1.f:0.f;
        settings.stringModel=sb::StringModel::fretContact;
        settings.direction=1;
        if(body==1) settings.wire[2].material=3;
        engine.configure(settings);
        engine.on(50,velocity,0,2,false);
        auto& v=engine.voice[2];
        float pressure=0, shift=0, lateralEnergy=0;
        for(int i=0;i<static_cast<int>(rate*.16);++i) {
            engine.tick();
            pressure=std::max(pressure,v.pick.pressure);
            shift=std::max(shift,v.tensionShift);
            const auto state=v.wave.at(.31f);
            lateralEnergy=std::max(lateralEnergy,std::abs(state.lateral));
            check(std::isfinite(state.normal) && std::isfinite(state.lateral),"Non-finite nonlinear wave state");
        }
        check(!v.pick.active() && v.pick.elapsed<rate*.009 && pressure>0.f,"Plectrum did not load and detach");
        check(v.pick.edge>0.f && lateralEnergy>1.e-4f,"Missing bevel slip or transverse motion");
        check(shift>0.f && shift<=.054f,"Tension feedback out of bounds");
    }
    sb::Engine engine; engine.prepare(rate);
    sb::Settings settings; settings.stringModel=sb::StringModel::fretContact;
    engine.configure(settings);
    auto& string=engine.voice[2];
    string.frets[0].displacement=.0007f;
    engine.tick();
    check(string.fretForce>0.f,"Fret did not oppose overlapping string");
    string.frets[0].displacement=-.0007f;
    engine.tick();
    check(string.fretForce==0.f,"Fret exerted force on a separated string");
    string.frets[3].displacement=string.frets[3].clearance+.0007f;
    engine.tick();
    check(string.fretForce>0.f,"A fret farther from the finger must also contact the string");

    const auto strat=sb::Settings::stratocaster();
    engine.clear();
    engine.configure(strat);
    engine.on(40,.70f,0,0,false);
    const auto openSweep=engine.voice[0].pick.sweep;
    engine.clear();
    engine.configure(strat);
    engine.on(64,.70f,0,0,false);
    check(std::abs(engine.voice[0].pick.sweep-openSweep)<1.e-7f,
          "Fretting must not lengthen the hand path for the same pluck");
}

void testLinearString(double rate) {
    const sb::FixedString lossless{.648,.002,70.,0.};
    const auto fundamental=std::sqrt(70./.002)*sb::pi/.648;
    check(std::abs(lossless.angularFrequency(7)-7*fundamental)<1.e-8,"Ideal tension spectrum");
    constexpr double at=.25,depth=.001;
    double reconstructed=0, shortSum=0;
    constexpr int terms=80;
    for(int n=1;n<=terms;++n) {
        reconstructed+=sb::FixedString::pluckCoefficient(n,at,depth)*std::sin(sb::pi*n*at);
        if(n==terms/2) shortSum=reconstructed;
    }
    const auto truncationBound=2*depth/(sb::pi*sb::pi*at*(1-at)*terms);
    check(std::abs(reconstructed-depth)<truncationBound && shortSum<reconstructed,
          "Triangular initial displacement did not converge within its Fourier tail bound");

    sb::Engine e; e.prepare(rate);
    sb::Settings settings; settings.coupling=0; settings.stringModel=sb::StringModel::linear;
    e.configure(settings);
    const auto& string=e.voice[2];
    e.on(50,.75f,0,2,false);
    check(std::abs(string.wave.at(.42f).normal)<1.e-5f && !string.pick.active(),"Ideal pluck has nonzero initial velocity");
    Data bridge;
    for(int i=0;i<static_cast<int>(.2*rate);++i) { e.tick(); bridge.push_back(string.wave.at(.23f).normal); }
    const int period=static_cast<int>(std::round(rate/sb::hertz(50)));
    const auto score=[&](int lag) {
        double ab=0,aa=0,bb=0;
        for(int t=period*3;t<period*12;++t) {
            ab+=bridge[t]*bridge[t+lag]; aa+=bridge[t]*bridge[t]; bb+=bridge[t+lag]*bridge[t+lag];
        }
        return ab/std::sqrt(aa*bb);
    };
    check(score(period)>.95 && score(period)>score(period-5) && score(period)>score(period+5),"Waveguide resonant pitch");
    check(string.tensionShift==0.f,"Nonlinear tension leaked into linear stage");
    for(const auto stage:{sb::StringModel::pickContact,sb::StringModel::tension}) {
        e.clear(); settings.stringModel=stage; e.configure(settings);
        e.on(50,.9f,0,2,false);
        check(string.pick.active(),"Stage did not add the plectrum contact");
        for(int i=0;i<static_cast<int>(.012*rate);++i) {
            e.tick();
            check(string.fretForce==0.f,"Fret collision leaked into an earlier stage");
        }
        check((string.tensionShift>0.f)==(stage==sb::StringModel::tension),"Tension is active in the wrong stage");
    }
}

void testEnergyTransfer(double rate) {
    sb::TravelingString wave;
    wave.prepare(rate);
    wave.tune({40,1,42},.648f,static_cast<float>(sb::hertz(40)),0,true,true);
    for(int i=1;i<100;++i) {
        const auto x=i*.01f;
        const auto contact=wave.contactAt(x);
        constexpr sb::Velocity force{.09f,-.03f};
        wave.applyForce(contact,force);
        const auto delta=wave.at(x)-contact.freeVelocity;
        check(std::abs(delta.normal-contact.mobility*force.normal)<1.e-5f &&
              std::abs(delta.lateral-contact.mobility*force.lateral)<1.e-5f,
              "Contact prediction differs from work deposited in the rails");
    }

    sb::Rail rail;
    rail.prepare(64);
    sb::FractionalReflection reflection;
    reflection.read(rail,10.f);
    for(int n=0;n<240;++n) {
        rail.advance({std::sin(n*.132f),0.f});
        const auto before=reflection.state.normal;
        const auto input=rail.sample(9).normal;
        const auto output=reflection.read(rail,9.98f+.39f*std::sin(n*.413f)).normal;
        const auto after=reflection.state.normal;
        check(std::abs(input*input+before*before-output*output-after*after)<4.e-6f,
              "Fractional reflection changed wave energy while its tap was fixed");
    }

    constexpr double frequency=210.,mass=.17;
    const auto omega=2.*rate*std::tan(sb::pi*frequency/rate);
    sb::BodyMode mode;
    mode.prepare(rate,frequency,0,mass,0,0);
    const auto energy=[&]() {
        const auto velocity=static_cast<double>(mode.velocity);
        const auto position=static_cast<double>(mode.position);
        return .5*mass*(velocity*velocity+omega*omega*position*position);
    };
    for(int n=0;n<1200;++n) {
        const float force=n<300 ? std::sin(n*.024f) : 0.f;
        const auto before=energy();
        const auto portVelocity=mode.predict()+mode.mobility*force;
        mode.update(force);
        const auto work=force*portVelocity/rate;
        check(std::abs(energy()-before-work)<2.e-9,"Bridge energy differs from saddle work");
    }
}

void testPickupSignalTransfer(double rate) {
    using Complex=std::complex<double>;
    for(const unsigned mask : {1u,3u}) {
        sb::StratPickupCircuit circuit;
        circuit.prepare(rate,mask,{0,0,0});
        Data impulse(static_cast<std::size_t>(.1*rate));
        for(std::size_t n=0;n<impulse.size();++n)
            impulse[n]=circuit.tick({n==0 ? 1.f : 0.f,0.f,0.f});
        for(const double hz : {80.,1000.,4000.,10000.}) {
            const auto angle=2.*sb::pi*hz/rate;
            const Complex s(0.,2.*rate*std::tan(.5*angle));
            const auto source=1./(6300.+s*2.5);
            auto admittance=1./250000.+1./1000000.+s*570.e-12+1./(250000.+1./(s*22.e-9))+source;
            if(mask==3u) admittance+=1./(5800.+s*2.20)+s*100.e-12;
            Complex response{};
            for(std::size_t n=0;n<impulse.size();++n)
                response+=static_cast<double>(impulse[n])*std::polar(1.,-angle*n);
            check(std::abs(response-source/admittance)<1.e-6,
                  "Pickup circuit disagrees with its complex node equation");
        }
    }

    sb::Engine reference,muted;
    reference.prepare(rate);
    muted.prepare(rate);
    auto settings=sb::Settings::stratocaster();
    reference.configure(settings);
    muted.configure(settings);
    reference.on(55,.78f,0,3,false);
    muted.on(55,.78f,0,3,false);
    const auto dcPole=std::exp(-2.*sb::pi*28./rate);
    float previous=0;
    for(int n=0;n<static_cast<int>(rate*.16);++n) {
        const auto direct=reference.tick();
        if(n==100) { settings.mix=0; muted.configure(settings); }
        if(n==2000) { settings.mix=1; muted.configure(settings); }
        const auto difference=muted.tick()-direct;
        if(n>2001)
            check(std::abs(difference-dcPole*previous)<1.e-6,"Pickup state changed while muted by the output blend");
        previous=difference;
    }
}

Data isolatedStroke(int body,int note,int string,float velocity,sb::StringModel model=sb::StringModel::pickContact,
                    float curve=1.58f,float bridgeCoupling=.22f) {
    sb::Settings settings;
    settings.direction=1;
    settings.gain=-9;
    settings.body=body;
    settings.mix=body>=2 ? 1.f : 0.f;
    settings.stringModel=model;
    settings.velocityCurve=curve;
    settings.coupling=bridgeCoupling;
    sb::Engine engine;
    engine.prepare(48000);
    engine.configure(settings);
    engine.on(note,velocity,0,string,false);
    Data samples;
    render(engine,21600,&samples);
    engine.off(note,0,string);
    render(engine,19200,&samples);
    return samples;
}

double level(const Data& data,int first,int last) {
    double energy=0;
    for(int i=first;i<last;++i) energy+=data[i]*data[i];
    return std::sqrt(energy/(last-first));
}

double partialAmplitude(const Data& data,int note,int harmonic,double time) {
    constexpr double rate=48000.;
    constexpr int halfWindow=1344;
    const auto center=static_cast<int>(std::round(time*rate));
    const auto angularRate=2*sb::pi*sb::hertz(note)*harmonic/rate;
    double real=0,imaginary=0;
    for(int i=-halfWindow;i<=halfWindow;++i) {
        const auto weight=.5+.5*std::cos(sb::pi*i/halfWindow);
        const auto sample=data[center+i]*weight;
        real+=sample*std::cos(angularRate*i);
        imaginary+=sample*std::sin(angularRate*i);
    }
    return 2*std::hypot(real,imaginary)/halfWindow;
}

void testSaddleDecay() {
    const auto coupled=isolatedStroke(0,51,2,96.f/127.f);
    const auto uncoupled=isolatedStroke(0,51,2,96.f/127.f,sb::StringModel::pickContact,1.58f,0.f);
    const auto slope=[](const Data& wave) {
        return 20*std::log10(partialAmplitude(wave,51,2,.33)/partialAmplitude(wave,51,2,.105))/.225;
    };
    check(slope(coupled)>slope(uncoupled)-3.7,"Saddle absorbs too much of the second harmonic around 311 Hz");
    check(partialAmplitude(coupled,51,2,.10)>partialAmplitude(coupled,51,1,.10),
          "Saddle calibration suppressed the radiated second harmonic");
}

void testVelocity() {
    for(int body:{0,2}) {
        double prior=0,soft=0;
        for(int velocity:{24,48,72,96,120}) {
            const auto samples=isolatedStroke(body,51,2,velocity/127.f);
            const auto held=level(samples,1200,5800);
            check(held>prior*1.1,"Velocity steps compressed or reversed");
            if(prior==0) soft=held;
            prior=held;
        }
        check(prior/soft>5.,"Weak to strong strokes lack dynamic range");
        const auto gentle=isolatedStroke(body,51,2,.35f,sb::StringModel::pickContact,.85f);
        const auto steep=isolatedStroke(body,51,2,.35f,sb::StringModel::pickContact,2.25f);
        check(level(gentle,1200,5800)>1.5*level(steep,1200,5800),"Velocity curve does not change excitation");
        std::cout<<(body==0 ? "Acoustic" : "DI")<<" velocity 24-120: "<<20*std::log10(prior/soft)<<" dB\n";
    }
}

void renderReferenceProbes(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    for(int body:{0,2}) for(auto model:{sb::StringModel::linear,sb::StringModel::pickContact}) {
        for(int velocity:{32,64,96,120}) {
            const auto name=std::string(body==0 ? "acoustic" : "di")+"-"+
                (model==sb::StringModel::linear ? "linear" : "pick")+"-"+std::to_string(velocity)+".wav";
            const auto file=folder/name;
            writeWave(file.string().c_str(),isolatedStroke(body,51,2,velocity/127.f,model));
        }
    }
}

void renderDecayProbes(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    constexpr std::array<std::array<int,2>,10> notes {{{40,0},{45,1},{50,2},{51,2},{52,2},
                                                      {53,2},{54,2},{55,3},{59,4},{64,5}}};
    for(const auto& [note,string]:notes) for(const auto coupling:{0.f,.22f}) {
        const auto name=std::to_string(note)+(coupling>0 ? "-coupled.wav" : "-uncoupled.wav");
        const auto file=folder/name;
        writeWave(file.string().c_str(),isolatedStroke(0,note,string,96.f/127.f,sb::StringModel::pickContact,1.58f,coupling));
    }
}

void testStratSelector() {
    sb::StratPickupCircuit bridge,parallel,middle;
    constexpr std::array<int,3> singles{0,0,0};
    bridge.prepare(48000,sb::pickupSelectorMasks[1],singles);
    parallel.prepare(48000,sb::pickupSelectorMasks[2],singles);
    middle.prepare(48000,sb::pickupSelectorMasks[3],singles);
    float bridgeVoltage=0,parallelVoltage=0,middleVoltage=0;
    for(int n=0;n<9000;++n) {
        bridgeVoltage=bridge.tick({1,0,0});
        parallelVoltage=parallel.tick({1,0,0});
        middleVoltage=middle.tick({1,0,0});
    }
    check(bridgeVoltage>.96f && parallelVoltage>.44f && parallelVoltage<.51f && middleVoltage==0.f,
          "Strat selector must disconnect or electrically load each pickup");

    auto p=sb::Settings::stratocaster(); p.variation=0;
    sb::Engine instrument; instrument.prepare(48000);
    std::array<Data,5> positions;
    for(int position=1;position<=5;++position) {
        instrument.clear(); p.pickupSelector=position; instrument.configure(p);
        render(instrument,2400);
        instrument.on(55,.72f,0,3,false);
        render(instrument,3600,&positions[position-1]);
        check(level(positions[position-1],1200,3600)>.006,"One Strat switch position is silent");
    }
    for(int position=1;position<5;++position)
        check(distance(positions[position-1],positions[position],1400)>.002,"Two adjacent selector positions sound identical");
    instrument.configure(sb::Settings::stratocaster());
    check(instrument.voice[3].top()==55 && render(instrument,1800)>.01f,
          "Switching pickups interrupted a held string");
}

void renderStratProbes(const std::filesystem::path& folder,float pickDistanceMm=0) {
    std::filesystem::create_directories(folder);
    for(int string=0;string<sb::count;++string) for(const bool wired:{false,true}) {
        auto p=sb::Settings::stratocaster(); p.variation=0; p.direction=1;
        if(pickDistanceMm>0) p.position=pickDistanceMm/(1000.f*p.scale);
        if(!wired) {
            p.pickupSelector=0;
            p.extraPickups={};
        }
        sb::Engine engine; engine.prepare(48000); engine.configure(p);
        const auto note=sb::tuning[string];
        engine.on(note,.78f,0,string,false);
        Data output;
        render(engine,72000,&output);
        const auto file=folder/(std::string(wired ? "bridge-" : "independent-")+std::to_string(note)+".wav");
        writeWave(file.string().c_str(),output,true);
    }
}

void renderStratBalance(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    for(const auto velocity:{48,96}) for(int selector=1;selector<=5;++selector) {
        for(int string=0;string<sb::count;++string) {
            auto p=sb::Settings::stratocaster();
            p.direction=1; p.variation=0; p.pickupSelector=selector;
            sb::Engine instrument; instrument.prepare(48000); instrument.configure(p);
            const auto note=sb::tuning[string];
            instrument.on(note,velocity/127.f,0,string,false);
            Data output;
            render(instrument,24000,&output);
            const auto name=std::to_string(selector)+"-"+std::to_string(velocity)+"-"+std::to_string(note)+".wav";
            writeWave((folder/name).string().c_str(),output);
        }
    }
}

void renderStratAttack(const std::filesystem::path& folder) {
    std::filesystem::create_directories(folder);
    for(const int rate : {44100,48000,96000}) {
        for(const std::string stage : {"linear","pick","tension","full","envelope"}) {
            for(int string=0;string<sb::count;++string) for(int fret : {0,5,12}) {
                auto settings=sb::Settings::stratocaster();
                settings.direction=1;
                settings.variation=0;
                if(stage=="linear") settings.stringModel=sb::StringModel::linear;
                if(stage=="pick") settings.stringModel=sb::StringModel::pickContact;
                if(stage=="tension") settings.stringModel=sb::StringModel::tension;
                if(stage=="envelope") { settings.attack=2; settings.sustain=.82f; }
                sb::Engine engine; engine.prepare(rate); engine.configure(settings);
                engine.on(sb::tuning[string]+fret,.78f,0,string,false);
                Data output;
                render(engine,rate/4,&output);
                auto path=folder/(stage+"-"+std::to_string(rate)+"-"+std::to_string(string)+"-"+std::to_string(fret)+".wav");
                writeWave(path.string().c_str(),output,true,rate);
            }
        }
    }
}

void renderStratSpectrumAudit(const std::filesystem::path& folder) {
    constexpr int rate=48000;
    std::filesystem::create_directories(folder);
    sb::Engine engine;
    engine.prepare(rate);
    for(int string=0;string<sb::count;++string) {
        for(const std::string stage : {"ideal","contact","tension","full","pickup-closer","pick-closer","both-closer"}) {
            auto settings=sb::Settings::stratocaster();
            settings.direction=1;
            settings.variation=0;
            if(stage=="ideal") settings.stringModel=sb::StringModel::linear;
            if(stage=="contact") settings.stringModel=sb::StringModel::pickContact;
            if(stage=="tension") settings.stringModel=sb::StringModel::tension;
            if(stage=="pickup-closer" || stage=="both-closer") settings.sensor-=.010f/settings.scale;
            if(stage=="pick-closer" || stage=="both-closer") settings.position=.100f/settings.scale;
            engine.configure(settings);
            engine.clear();
            engine.on(sb::tuning[string],.78f,0,string,false);
            Data output;
            render(engine,rate/2,&output);
            writeWave((folder/(stage+"-"+std::to_string(string)+".wav")).string().c_str(),output,true);
        }
    }
    sb::StratPickupCircuit circuit;
    circuit.prepare(rate,1,{0,0,0});
    Data impulse(rate);
    for(int n=0;n<rate;++n) impulse[n]=circuit.tick({n==0 ? 1.f : 0.f,0,0});
    writeWave((folder/"circuit.wav").string().c_str(),impulse,true);

    auto settings=sb::Settings::stratocaster();
    engine.configure(settings);
    auto& wave=engine.voice[0].wave;
    double minimum=1.,maximum=0.,maxMismatch=0.;
    for(int k=0;k<=100;++k) {
        const auto position=(50.f+k/100.f)/wave.travel;
        wave.clear();
        const auto point=wave.contactAt(position);
        wave.applyForce(point,{1.f,0});
        const auto immediateResponse=wave.at(position).normal*wave.impedance;
        maxMismatch=std::max(maxMismatch,std::abs(immediateResponse/(point.mobility*wave.impedance)-1.));
        minimum=std::min<double>(minimum,immediateResponse);
        maximum=std::max<double>(maximum,immediateResponse);
    }
    std::ofstream measured(folder/"contact-grid.txt");
    measured<<"Same force and wire, sweep one sample of spatial position with no time advance.\n"
            <<"Immediate velocity change / ideal 1/Z: "<<minimum<<" to "<<maximum<<'\n'
            <<"Maximum relative error versus the discrete contact solver: "<<maxMismatch<<'\n';
}

void renderStratDynamics(const std::filesystem::path& folder) {
    constexpr int rate=48000;
    std::filesystem::create_directories(folder);
    sb::Engine engine;
    engine.prepare(rate);
    std::ofstream contact(folder/"contact.csv");
    contact<<"config,string,fret,load_ms,release_ms,peak_force,force_at_release,deflection_m,work_j\n";
    for(const std::string preset : {"base","soft","hard","light","strong","neck","mixed","middle","neck-mixed"}) {
        for(int string=0;string<sb::count;++string) for(int fret=0;fret<=24;fret+=4) {
            auto settings=sb::Settings::stratocaster();
            settings.direction=1;
            settings.variation=0;
            const auto velocity=preset=="light" ? 42.f/127.f : (preset=="strong" ? 112.f/127.f : .70f);
            if(preset=="soft") settings.hardness=.15f;
            if(preset=="hard") settings.hardness=.85f;
            if(preset=="neck") settings.pickupSelector=5;
            if(preset=="mixed") settings.pickupSelector=2;
            if(preset=="middle") settings.pickupSelector=3;
            if(preset=="neck-mixed") settings.pickupSelector=4;
            engine.configure(settings);
            engine.clear();
            const auto note=sb::tuning[string]+fret;
            engine.on(note,velocity,0,string,false);
            auto& voice=engine.voice[string];
            Data output;
            float peak=0,atRelease=0,deflection=0,work=0;
            int load=0,release=0;
            for(int n=0;n<rate*9/10;++n) {
                if(n==rate/2) engine.off(note,0,string);
                const auto before=voice.pick.deflection;
                const bool wasLoading=voice.pick.loading>0;
                const bool wasActive=voice.pick.active();
                output.push_back(engine.tick());
                if(wasActive) {
                    work+=voice.pick.pressure*(voice.pick.deflection-before);
                    peak=std::max(peak,voice.pick.pressure);
                    if(wasLoading && voice.pick.loading==0) {
                        load=n+1;
                        atRelease=voice.pick.pressure;
                        deflection=voice.pick.deflection;
                    }
                    if(!voice.pick.active()) release=n+1;
                }
            }
            const auto name=preset+"-"+std::to_string(string)+"-"+std::to_string(fret)+".wav";
            writeWave((folder/name).string().c_str(),output,true,rate);
            contact<<preset<<','<<string<<','<<fret<<','<<load*1000./rate<<','<<(release-load)*1000./rate
                <<','<<peak<<','<<atRelease<<','<<deflection<<','<<work<<'\n';
        }
    }
    const auto circuits=folder/"circuit";
    std::filesystem::create_directories(circuits);
    for(int selector=1;selector<=5;++selector) for(int slot=0;slot<sb::pickupCount;++slot) {
        if(!sb::selectorConnects(selector,slot)) continue;
        sb::StratPickupCircuit circuit;
        circuit.prepare(rate,sb::pickupSelectorMasks[selector],{0,0,0});
        Data impulse(static_cast<std::size_t>(rate/10));
        std::array<float,3> source{};
        source[slot]=1.f;
        for(auto& sample:impulse) {
            sample=circuit.tick(source);
            source[slot]=0.f;
        }
        const auto path=circuits/(std::to_string(selector)+"-"+std::to_string(slot)+".wav");
        writeWave(path.string().c_str(),impulse,true,rate);
    }
}

void measureStratHeadroom() {
    constexpr int rate=48000;
    sb::Engine engine;
    engine.prepare(rate);
    float worst=0;
    for(int selection=1;selection<=5;++selection) for(float hardness : {.15f,.48f,.85f}) {
        auto settings=sb::Settings::stratocaster();
        settings.pickupSelector=selection;
        settings.hardness=hardness;
        settings.variation=0;
        for(int fret=0;fret<=24;fret+=4) {
            for(int spacing : {0,96,288}) {
                engine.configure(settings);
                engine.clear();
                for(int n=0;n<4800;++n) {
                    for(int string=0;string<sb::count;++string)
                        if(n==spacing*string) engine.on(sb::tuning[string]+fret,1.f,0,string,false);
                    worst=std::max(worst,std::abs(engine.tick()));
                }
            }
        }
    }
    std::cout<<"Six strings at MIDI velocity 127, five pickup positions, three pick hardnesses and strum spacings.\n"
             <<"Peak: "<<worst<<" ("<<20*std::log10(worst)<<" dBFS)\n";
}

void testPerformanceIndicators() {
    sb::PerformanceIndicators state;
    const auto threshold=sb::PerformanceIndicators::thirtySecondSamples(48000.,120.);
    check(threshold==3000.,"Incorrect 1/32-note timing");
    state.strike(0,0,100,threshold);
    state.strike(1,2,3099,threshold);
    state.strike(1,4,3100,threshold);
    auto frame=state.withRings({0,4,-1,-1,-1,-1});
    check(frame[0]==(1u|(1u<<25)) && frame[1]==((1u<<2)|(1u<<4)|(5u<<25)),
          "The latest group lost a recent note or a sounding ring");
    frame=state.withRings({0,-1,-1,-1,-1,-1});
    check(frame[1]==((1u<<2)|(1u<<4)),"Release erased the recent note group");
    state.strike(2,5,6100,threshold);
    frame=state.withRings({0,-1,5,-1,-1,-1});
    check(frame[0]==(1u<<25) && frame[1]==0 && frame[2]==((1u<<5)|(6u<<25)),
          "A gap of exactly 1/32 did not start a new group");
    const auto slower=sb::PerformanceIndicators::thirtySecondSamples(48000.,90.);
    state.strike(3,0,10099,slower);
    check(state.latest[2] && state.latest[3],"Tempo change was not reflected in grouping");
}

struct StrokeLevels { double head=0,hold=0; float collision=0; };

StrokeLevels measureStroke(sb::Engine& engine,sb::Settings settings,int string,int fret,int direction,float velocity,bool vary) {
    settings.direction=direction;
    engine.clear(); engine.configure(settings);
    engine.on(sb::tuning[string]+fret,velocity,0,string,vary);
    Data wave;
    float collision=0;
    for(int n=0;n<5400;++n) {
        wave.push_back(engine.tick());
        collision=std::max(collision,engine.voice[string].fretForce);
    }
    return {level(wave,0,864),level(wave,1440,5040),collision};
}

void writeStrokeMap(const std::filesystem::path& file) {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream result(file);
    result<<"selector,string,fret,pick_point,head_down_up_db,hold_down_up_db,down_fret_force,up_fret_force\n";
    sb::Engine engine; engine.prepare(48000);
    auto p=sb::Settings::stratocaster();
    for(int selector:{1,2,3,4,5}) for(float point:{.14f,.21f,.38f}) for(int string=0;string<sb::count;++string) {
        for(int fret:{0,5,12,17}) {
            p.pickupSelector=selector; p.position=point;
            const auto down=measureStroke(engine,p,string,fret,1,.76f,true);
            const auto up=measureStroke(engine,p,string,fret,2,.76f,true);
            result<<selector<<','<<6-string<<','<<fret<<','<<point<<','<<20*std::log10(down.head/up.head)<<','
                  <<20*std::log10(down.hold/up.hold)<<','<<down.collision<<','<<up.collision<<'\n';
        }
    }
}

void testStratStringAndStrokeBalance() {
    sb::Engine engine; engine.prepare(48000);
    auto p=sb::Settings::stratocaster();
    auto quietest=1.0;
    double loudest=0.;
    for(int string=0;string<sb::count;++string) {
        const auto volume=measureStroke(engine,p,string,0,1,96.f/127.f,false).hold
                          /sb::stratRegisterGain(sb::tuning[string]);
        quietest=std::min(quietest,volume);
        loudest=std::max(loudest,volume);
    }
    check(quietest/loudest>.67,"Strat bridge output slopes across strings");

    p.position=.38f;
    for(int string:{3,4,5}) {
        const auto down=measureStroke(engine,p,string,17,1,.76f,true);
        const auto up=measureStroke(engine,p,string,17,2,.76f,true);
        check(down.head/up.head>.67 && down.hold/up.hold>.67,"Downstroke chokes near a high fret");
        check(up.head/down.head>.67 && up.hold/down.hold>.67,"Upstroke chokes near a high fret");
    }

    engine.clear(); p.position=.21f; p.direction=0; p.variation=0; engine.configure(p);
    double downEnergy=0,upEnergy=0;
    for(int stroke=0;stroke<8;++stroke) {
        engine.on(52,.78f,0,2);
        Data samples;
        render(engine,3900,&samples);
        engine.off(52,0,2);
        render(engine,1200);
        const auto amplitude=level(samples,720,3200);
        auto& energy=stroke%2==0 ? downEnergy : upEnergy;
        energy+=amplitude*amplitude;
    }
    check(downEnergy/upEnergy>.56 && downEnergy/upEnergy<1.78,"Repeated strokes have a directional volume bias");
}
}
int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--physics") {
            for(const auto rate : {44100.0,48000.0,96000.0}) {
                testLinearString(rate);
                testPickContact(rate);
                testEnergyTransfer(rate);
                testPickupSignalTransfer(rate);
            }
            testSustainPedal();
            testArticulationsAndPickups();
            testVelocity();
            testSaddleDecay();
            testStratSelector();
            testStratStringAndStrokeBalance();
            testPerformanceIndicators();
            std::cout<<"Waveguide pitch, staged nonlinearities, velocity, pedal, pickups and note endings: PASS\n";
            return 0;
        }
        if(argc==2 && std::string(argv[1])=="--strat-headroom") {measureStratHeadroom();return 0;}
        if(argc==3 && std::string(argv[1])=="--tone-set") {renderOpenStrings(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--reference-probes") {renderReferenceProbes(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--decay-probes") {renderDecayProbes(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--strat-probes") {renderStratProbes(argv[2]);return 0;}
        if(argc==4 && std::string(argv[1])=="--strat-probes") {
            const auto distance=std::stof(argv[3]);
            check(std::isfinite(distance) && distance>0 && distance<648,"Pick distance must be between 0 and 648 mm");
            renderStratProbes(argv[2],distance);
            return 0;
        }
        if(argc==3 && std::string(argv[1])=="--strat-balance") {renderStratBalance(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--strat-attack") {renderStratAttack(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--strat-spectrum-audit") {renderStratSpectrumAudit(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--strat-dynamics") {renderStratDynamics(argv[2]);return 0;}
        if(argc==3 && std::string(argv[1])=="--stroke-map") {writeStrokeMap(argv[2]);return 0;}
        auto p=sb::Settings::stratocaster();
        const auto control=repeats(true,p), actual=repeats(false,p);
        check(std::equal(control.begin(),control.begin()+1024,control.begin()+6600),"Control is not repeatable");
        double lo=10000,hi=0;
        int differences=0;
        for(int i=0;i<8;++i) {
            const auto centroid=spectrum(actual,static_cast<std::size_t>(6600*i));
            std::cout<<"Stroke "<<i+1<<" centroid: "<<centroid<<" Hz\n";
            lo=std::min(lo,centroid);hi=std::max(hi,centroid);
            if(i>0) {
                Data stroke(actual.begin()+6600*i,actual.begin()+6600*i+1024);
                if(distance(actual,stroke)>.018) ++differences;
            }
        }
        check(hi-lo>65 && differences>=5,"Repeated attacks are too similar");
        for(const auto rate : {44100.0,48000.0,96000.0}) {
            testLegato(rate);
            testPickContact(rate);
        }
        testPickupPosition();
        testSustainPedal();
        auto soft=p;soft.body=1;soft.mix=0;soft.wire[2]={50,3,29};
        check(distance(repeats(false,soft),actual)>.04,"String and sound route ignored");
        std::cout<<"Attack centroid spread: "<<hi-lo<<" Hz; distinct normalized attacks "<<differences<<"/7.\n";
        std::cout<<"Hammer-on, pull-off, release at 44.1/48/96 kHz: PASS\n";
        std::cout<<"Move magnetic pickup during sustain: PASS\n";
        std::cout<<"Nonlinear pick, tension and fret states at 44.1/48/96 kHz: PASS\n";
        std::cout<<"Sustain pedal, release, retrigger and channel isolation: PASS\n";
        if(argc==3) {writeWave(argv[1],control);writeWave(argv[2],actual);}
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<"\n"; return 1;
    }
}

