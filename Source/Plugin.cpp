
#include "Plugin.h"

using namespace juce;
namespace {
constexpr const char* ids[] {"attack","decay","sustain","release","gain","variation","position","hardness","mute",
    "playing","direction","body","bridge","pickup","sensor","mix","coupling","scale","velocity","bend"};
const char* names[] {"Attack","Decay","Sustain","Release","Output","Stroke Variation","Pick Position","Pick Hardness","Palm Mute",
    "Playing","Stroke Direction","Body","Bridge","Pickup","Sensor Position","Pickup Mix","String Coupling","Scale","Preview Velocity","Bend Range"};
constexpr const char* extraIds[] {"naturalLength","manualDampLength","noteEnd","pickupLevel",
    "pickup2","sensor2","pickupLevel2","pickup3","sensor3","pickupLevel3",
    "ksFollow","ksNatural","ksDamp","ksLegato","ksPick","ksAlternate","ksDown","ksUp","stringModel","velocityCurve","pickupSelector"};
}
String Processor::id(int i) {
    if (i < wireStart) return ids[i];
    if (i >= naturalLength) return extraIds[i-naturalLength];
    static constexpr const char* suffix[] {"Note","Material","Gauge"};
    return "s" + String((i-wireStart)/3+1) + suffix[(i-wireStart)%3];
}
StringArray Processor::options(int i) {
    if(i>=keyswitchStart && i<legacyStringModel) {
        StringArray keys{String::fromUTF8(u8"关闭")};
        for(int midi=firstKeyswitchNote;midi<=lastKeyswitchNote;++midi) keys.add(MidiMessage::getMidiNoteName(midi,true,true,4));
        return keys;
    }
    switch(i) {
    case playing: return {String::fromUTF8(u8"自动连奏"),String::fromUTF8(u8"每音拨弦")};
    case direction: return {String::fromUTF8(u8"交替拨弦"),String::fromUTF8(u8"下拨"),String::fromUTF8(u8"上拨")};
    case body: return {String::fromUTF8(u8"钢弦木琴"),String::fromUTF8(u8"古典木琴"),String::fromUTF8(u8"实心电琴"),String::fromUTF8(u8"半空心琴")};
    case bridge: return {String::fromUTF8(u8"木质固定桥"),String::fromUTF8(u8"金属固定桥"),String::fromUTF8(u8"颤音琴桥")};
    case pickup: return {String::fromUTF8(u8"单线圈"),String::fromUTF8(u8"双线圈"),String::fromUTF8(u8"压电")};
    case pickup2: case pickup3: { auto list=options(pickup); list.add(String::fromUTF8(u8"关闭")); return list; }
    case pickupSelector: return {String::fromUTF8(u8"自定义"),String::fromUTF8(u8"桥"),String::fromUTF8(u8"桥＋中"),
                                  String::fromUTF8(u8"中"),String::fromUTF8(u8"中＋颈"),String::fromUTF8(u8"颈")};
    default: return {String::fromUTF8(u8"普通钢弦"),String::fromUTF8(u8"钢芯绕弦"),String::fromUTF8(u8"尼龙单弦"),String::fromUTF8(u8"尼龙芯绕弦")};
    }
}
AudioProcessorValueTreeState::ParameterLayout Processor::layout() {
    AudioProcessorValueTreeState::ParameterLayout result;
    const auto initial=sb::Settings::stratocaster();
    const auto scalar=[&](int i,float lo,float hi,float step,float v,float skew=1.f) {
        result.add(std::make_unique<AudioParameterFloat>(ParameterID{id(i),1},i<wireStart?String(names[i]):id(i),
            NormalisableRange<float>(lo,hi,step,skew),v));
    };
    const auto pick=[&](int i,int v=0) {
        result.add(std::make_unique<AudioParameterChoice>(ParameterID{id(i),1},i<wireStart?String(names[i]):id(i),options(i),v));
    };
    scalar(attack,0,400,1,initial.attack,.5f); scalar(decay,0,1600,1,initial.decay,.55f);
    scalar(sustain,0,100,1,100*initial.sustain);
    scalar(gain,-36,3,.5f,-9);
    scalar(variation,0,100,1,68); scalar(position,5,65,1,21); scalar(hardness,0,100,1,48); scalar(mute,0,100,1,100*initial.mute);
    pick(playing); pick(direction); pick(body,initial.body); pick(bridge,initial.bridge); pick(pickup);
    scalar(sensor,sb::minSensorPercent,sb::legacyMaxSensorPercent,1,100*initial.sensor);
    scalar(mix,0,100,1,100*initial.mix); scalar(coupling,0,100,1,100*initial.coupling); scalar(scale,540,710,1,648);
    scalar(velocity,1,100,1,78); scalar(bendRange,1,12,1,2);
    for(int i=0;i<6;++i) {
        const auto j=wireStart+i*3;
        scalar(j,24,80,1,static_cast<float>(sb::tuning[i]));
        pick(j+1,i<3 ? 1 : 0);
        scalar(j+2,6,75,.5f,initial.wire[i].gauge);
    }
    result.add(std::make_unique<AudioParameterFloat>(ParameterID{id(naturalLength),1},"Natural Release (R)",
        NormalisableRange<float>(0.f,18000.f,1.f,.55f),210.f));
    scalar(manualDampLength,5,1200,1,45,.45f);
    scalar(pickupLevel,0,100,1,100);
    pick(pickup2); scalar(sensor2,sb::minSensorPercent,sb::legacyMaxSensorPercent,1,100*initial.pickupSlot(1).position);
    scalar(pickupLevel2,0,100,1,100);
    pick(pickup3); scalar(sensor3,sb::minSensorPercent,sb::legacyMaxSensorPercent,1,100*initial.pickupSlot(2).position);
    scalar(pickupLevel3,0,100,1,100);
    for(int i=keyswitchStart+firstArticulation;i<legacyStringModel;++i) pick(i,i-keyswitchStart+1);
    scalar(velocityCurve,.70f,2.80f,.01f,1.58f);
    pick(pickupSelector,initial.pickupSelector);
    return result;
}
Processor::Processor() : AudioProcessor(BusesProperties().withOutput("Output", AudioChannelSet::stereo(),true)),
    state(*this,nullptr,"StringBenchState",layout()) {
    for (int i=0;i<paramCount;++i) raw[static_cast<size_t>(i)]=state.getRawParameterValue(id(i));
    for (auto& i:active) i.store(-1);
    for (auto& i:activeArticulations) i.store(-1);
    for (auto& i:indicatorFrame) i.store(0);
}
void Processor::prepareToPlay(double sr,int) {
    model.prepare(sr); switchNotes={};
    sampleRateForGrouping=sr;
    groupSamples=sb::PerformanceIndicators::thirtySecondSamples(sr,120.);
    sampleClock=0;
    indicators={};
    publishIndicators({});
    for(auto& action:activeArticulations) action.store(-1,std::memory_order_relaxed);
}
void Processor::publishIndicators(const sb::PerformanceIndicators::Frame& frame) {
    if(frame==lastIndicatorFrame) return;
    indicatorVersion.fetch_add(1);
    for(std::size_t i=0;i<frame.size();++i) indicatorFrame[i].store(frame[i]);
    indicatorVersion.fetch_add(1);
    lastIndicatorFrame=frame;
}
bool Processor::readIndicators(sb::PerformanceIndicators::Frame& frame) const {
    const auto version=indicatorVersion.load();
    if(version&1u) return false;
    sb::PerformanceIndicators::Frame next;
    for(std::size_t i=0;i<next.size();++i) next[i]=indicatorFrame[i].load();
    if(indicatorVersion.load()!=version) return false;
    frame=next;
    return true;
}
bool Processor::isBusesLayoutSupported(const BusesLayout& b) const {
    const auto layout=b.getMainOutputChannelSet();
    return layout==AudioChannelSet::mono() || layout==AudioChannelSet::stereo();
}
void Processor::queueNote(int note,bool down,int onString) {
    const auto scope=fifo.write(1);
    if(scope.blockSize1>0) messages[static_cast<size_t>(scope.startIndex1)]={note,onString,down};
    else if(scope.blockSize2>0) messages[static_cast<size_t>(scope.startIndex2)]={note,onString,down};
    else panic.store(true);
}
void Processor::allOff() { panic.store(true); }
int Processor::keyswitchFor(int note) const {
    if(note<firstKeyswitchNote || note>lastKeyswitchNote) return -1;
    for(int i=keyswitchStart+firstArticulation;i<legacyStringModel;++i)
        if(roundToInt(value(i))==note-firstKeyswitchNote+1) return i-keyswitchStart;
    return -1;
}
void Processor::noteEvent(int note,bool down,float strength,int channel,int string) {
    auto& switched=switchNotes[channel][note];
    if(!down && string<0 && switched) {
        if(keyswitchFor(note)==firstArticulation) {
            activeArticulations[0].store(-1,std::memory_order_relaxed);
            model.setTouchMute(channel,false);
        }
        switched=false;
        return;
    }
    if(down && string<0) {
        const auto action=keyswitchFor(note);
        if(action>=0) {
            switched=true;
            model.keySwitch(channel,static_cast<sb::KeyArticulation>(action));
            if(action==firstArticulation) model.setTouchMute(channel,true);
            const size_t group=action<=static_cast<int>(sb::KeyArticulation::damp) ? 0
                : action<=static_cast<int>(sb::KeyArticulation::pick) ? 1 : 2;
            activeArticulations[group].store(action,std::memory_order_relaxed);
            return;
        }
    }
    if(down) {
        const auto accepted=model.on(note,strength,channel,string);
        if(accepted>=0)
            indicators.strike(accepted,note-model.settings.wire[accepted].note,sampleClock,groupSamples);
    } else model.off(note,channel,string);
}
void Processor::handle(const MidiMessage& m) {
    const auto ch=m.getChannel()-1;
    if(m.isNoteOn()) noteEvent(m.getNoteNumber(),true,m.getFloatVelocity(),ch);
    else if(m.isNoteOff()) noteEvent(m.getNoteNumber(),false,0.f,ch);
    else if(m.isPitchWheel()) model.pitchBend(ch,((m.getPitchWheelValue()-8192)/8192.f)*value(bendRange));
    else if(m.isControllerOfType(64)) model.sustainPedal(ch,m.getControllerValue()>=64);
    else if(m.isAllNotesOff() || m.isAllSoundOff()) { model.releaseChannel(ch); switchNotes[ch]={}; }
    else if(m.isControllerOfType(121)) { model.sustainPedal(ch,false); model.setTouchMute(ch,false); model.pitchBend(ch,0.f); }
}
void Processor::processBlock(AudioBuffer<float>& buffer,MidiBuffer& midi) {
    ScopedNoDenormals guard;
    if(const auto* playhead=getPlayHead())
        if(const auto position=playhead->getPosition())
            if(const auto bpm=position->getBpm(); bpm && std::isfinite(*bpm) && *bpm>0.)
                groupSamples=sb::PerformanceIndicators::thirtySecondSamples(sampleRateForGrouping,*bpm);
    sb::Settings p;
    p.attack=value(attack);p.decay=value(decay);p.sustain=value(sustain)*.01f;p.gain=value(gain);
    p.variation=value(variation)*.01f;p.position=value(position)*.01f;p.hardness=value(hardness)*.01f;p.mute=value(mute)*.01f;
    p.playing=roundToInt(value(playing));p.direction=roundToInt(value(direction));p.body=roundToInt(value(body));
    p.bridge=roundToInt(value(bridge));p.pickup=roundToInt(value(pickup));p.sensor=value(sensor)*.01f;
    p.mix=value(mix)*.01f;p.coupling=value(coupling)*.01f;p.scale=value(scale)*.001f;
    p.naturalMs=value(naturalLength); p.dampMs=value(manualDampLength);
    p.stringModel=sb::StringModel::fretContact;
    p.pickupSelector=roundToInt(value(pickupSelector));
    p.velocityCurve=value(velocityCurve);
    p.primaryLevel=value(pickupLevel)*.01f;
    for(int i=1;i<sb::pickupCount;++i)
        p.extraPickups[i-1]={roundToInt(value(pickupTypes[i])),value(pickupPositions[i])*.01f,value(pickupLevels[i])*.01f};
    for(int i=0;i<6;++i) {
        const auto j=wireStart+i*3;
        p.wire[i]={roundToInt(value(j)),roundToInt(value(j+1)),value(j+2)};
    }
    model.configure(p);
    {
        const auto read=fifo.read(fifo.getNumReady());
        const auto consume=[&](int first,int n) {
            for(int k=0;k<n;++k) {
                const auto& m=messages[static_cast<size_t>(first+k)];
                noteEvent(m.note,m.down,value(velocity)*.01f,16,m.string);
            }
        };
        consume(read.startIndex1,read.blockSize1); consume(read.startIndex2,read.blockSize2);
    }
    if(panic.exchange(false)) {
        model.releaseAll(); switchNotes={};
        for(auto& action:activeArticulations) action.store(-1,std::memory_order_relaxed);
    }
    auto i=midi.begin(); const auto end=midi.end();
    float peak=0;
    for(int n=0;n<buffer.getNumSamples();++n,++sampleClock) {
        while(i!=end && (*i).samplePosition<=n) { handle((*i).getMessage()); ++i; }
        const auto y=model.tickStereo();
        if(buffer.getNumChannels()==1) buffer.setSample(0,n,y.mid());
        if(buffer.getNumChannels()==2) {
            buffer.setSample(0,n,y.left);
            buffer.setSample(1,n,y.right);
        }
        peak=std::max({peak,std::abs(y.left),std::abs(y.right)});
    }
    std::array<int,sb::count> soundingFrets;
    for(int s=0;s<sb::count;++s) {
        const auto& string=model.voice[s];
        active[static_cast<size_t>(s)].store(string.top(),std::memory_order_relaxed);
        soundingFrets[s]=string.amp.stage!=sb::Envelope::idle ? string.note-p.wire[s].note : -1;
    }
    publishIndicators(indicators.withRings(soundingFrets));
    output.store(std::max(peak,output.load(std::memory_order_relaxed)*.84f),std::memory_order_relaxed);
    midi.clear();
}
void Processor::setValue(int i,float x) {
    if(auto* p=state.getParameter(id(i))) {
        p->beginChangeGesture(); p->setValueNotifyingHost(p->convertTo0to1(x)); p->endChangeGesture();
    }
}
void Processor::applyPreset(int index) {
    allOff(); preset.store(index);
    if(index==2) {
        const auto strat=sb::Settings::stratocaster();
        setValue(body,2); setValue(bridge,static_cast<float>(strat.bridge));
        for(int i=0;i<sb::pickupCount;++i) {
            const auto slot=strat.pickupSlot(i);
            setValue(pickupTypes[i],static_cast<float>(slot.type));
            setValue(pickupPositions[i],100*slot.position);
            setValue(pickupLevels[i],100*slot.level);
        }
        setValue(pickupSelector,static_cast<float>(strat.pickupSelector));
        setValue(mix,100*strat.mix); setValue(coupling,100*strat.coupling); setValue(scale,1000*strat.scale);
        setValue(hardness,100*strat.hardness); setValue(mute,100*strat.mute);
        for(int i=0;i<sb::count;++i) {
            const auto wire=strat.wire[i];
            setValue(wireStart+i*3,static_cast<float>(wire.note));
            setValue(wireStart+i*3+1,static_cast<float>(wire.material));
            setValue(wireStart+i*3+2,wire.gauge);
        }
        return;
    }
    setValue(body,static_cast<float>(index));
    setValue(pickupSelector,0);
    setValue(bridge,index<=1?0.f:1.f);
    setValue(pickup,index==3?1.f:0.f);
    setValue(sensor,index==3?6.f:18.f);
    setValue(pickupLevel,100.f);
    setValue(pickup2,index<2?static_cast<float>(sb::disabledPickup):(index==3?1.f:0.f));
    setValue(sensor2,index==3?22.f:15.f);
    setValue(pickupLevel2,65.f);
    setValue(pickup3,static_cast<float>(sb::disabledPickup));
    setValue(sensor3,23.f);
    setValue(pickupLevel3,0.f);
    setValue(mix,index==3?65.f:0.f);
    setValue(coupling,index<=1?22.f:12.f);
    setValue(scale,index==1?650.f:648.f);
    setValue(hardness,index==1?29.f:48.f);
    constexpr float nylon[] {44,35,29,40,33,28};
    for(int i=0;i<6;++i) {
        const auto j=wireStart+i*3;
        setValue(j,static_cast<float>(sb::tuning[i]));
        setValue(j+1,static_cast<float>((i<3?1:0)+(index==1?2:0)));
        setValue(j+2,index==1?nylon[i]:sb::diameters[i]);
    }
}
void Processor::getStateInformation(MemoryBlock& data) {
    auto tree=state.copyState(); tree.setProperty("preset",preset.load(),nullptr);
    tree.setProperty("releaseTimesVersion",1,nullptr);
    if(auto xml=tree.createXml()) copyXmlToBinary(*xml,data);
}
void Processor::setStateInformation(const void* data,int bytes) {
    if(auto xml=getXmlFromBinary(data,bytes); xml && xml->hasTagName(state.state.getType())) {
        auto tree=ValueTree::fromXml(*xml);
        const auto obsoleteModel=tree.getChildWithProperty("id",id(legacyStringModel));
        if(obsoleteModel.isValid()) tree.removeChild(obsoleteModel,nullptr);
        if(!tree.hasProperty("releaseTimesVersion")) {
            const auto savedRelease=tree.getChildWithProperty("id",id(release));
            const auto savedMode=tree.getChildWithProperty("id",id(noteEnd));
            auto natural=tree.getChildWithProperty("id",id(naturalLength));
            if(!natural.isValid()) {
                natural=ValueTree("PARAM");
                natural.setProperty("id",id(naturalLength),nullptr);
                tree.appendChild(natural,nullptr);
            }
            const auto previous=static_cast<float>(natural.getProperty("value",4500.f));
            const auto wasNatural=static_cast<int>(savedMode.getProperty("value",0))==1;
            const auto releaseMs=(wasNatural || previous!=4500.f) ? previous
                : static_cast<float>(savedRelease.getProperty("value",210.f));
            natural.setProperty("value",releaseMs,nullptr);
            for(int i : std::array<int,4>{release,noteEnd,keyswitchStart,keyswitchStart+1}) {
                const auto obsolete=tree.getChildWithProperty("id",id(i));
                if(obsolete.isValid()) tree.removeChild(obsolete,nullptr);
            }
        }
        for(int i=naturalLength;i<paramCount;++i) {
            const auto name=id(i);
            if(tree.getChildWithProperty("id",name).isValid()) continue;
            auto* parameter=state.getParameter(name);
            if(parameter==nullptr) continue;
            ValueTree child("PARAM");
            child.setProperty("id",name,nullptr);
            auto v=parameter->convertFrom0to1(parameter->getDefaultValue());
            switch(i) {
                case pickupSelector: v=0.f; break;
                case pickup2: case pickup3: v=static_cast<float>(sb::disabledPickup); break;
                case sensor2: v=12.f; break;
                case sensor3: v=6.f; break;
                case pickupLevel2: v=65.f; break;
                case pickupLevel3: v=45.f; break;
                default: break;
            }
            child.setProperty("value",v,nullptr);
            tree.appendChild(child,nullptr);
        }
        preset.store(jlimit(0,3,static_cast<int>(tree.getProperty("preset",0))));
        state.replaceState(tree);
    }
}
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor; }

