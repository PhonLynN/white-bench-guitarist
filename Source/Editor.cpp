
#include "Plugin.h"
#include "GuitarGeometry.h"
#include <juce_gui_basics/juce_gui_basics.h>

namespace {
using namespace juce;
using FloatBox = Rectangle<float>;
constexpr int designWidth=1120, designHeight=661;
const Colour ink(0xff191919), quiet(0xff676767), hair(0xffdedede), light(0xfff6f6f6);
String zh(const char* t) { return String::fromUTF8(t); }
Font misans(float size,bool bold=false) { return Font(FontOptions("MiSans",bold ? "Semibold" : "Regular",size)); }


void label(Graphics& g,const String& text,int x,int y,int w,int h,float size=14,Colour c=ink,bool bold=false,Justification align=Justification::centredLeft) {
    g.setColour(c); g.setFont(misans(size,bold)); g.drawFittedText(text,x,y,w,h,align,1,.82f);
}
void line(Graphics& g,float x,float y,float xx,float yy,Colour c=hair,float width=1.f) {
    g.setColour(c); g.drawLine(x,y,xx,yy,width);
}
void glass(Graphics& g,FloatBox frame,float corner,bool dark=false,bool shadow=true) {
    if(shadow) {
        Path contact; contact.addRoundedRectangle(frame,corner);
        DropShadow(Colours::black.withAlpha(.044f),9,{0,4}).drawForPath(g,contact);
    }
    g.setColour(dark?Colour(0xff202020):Colours::white);
    g.fillRoundedRectangle(frame,corner);
    g.setColour(dark?Colour(0xff202020):Colour(0xffdedede));
    g.drawRoundedRectangle(frame.reduced(.5f),corner,1.f);
}

class Look final : public LookAndFeel_V4 {
public:
    Look() {
        setColour(ComboBox::textColourId,ink); setColour(PopupMenu::backgroundColourId,Colours::white);
        setColour(PopupMenu::textColourId,ink); setColour(PopupMenu::highlightedBackgroundColourId,Colour(0xffececec));
        setColour(PopupMenu::highlightedTextColourId,ink); setColour(ComboBox::outlineColourId,hair);
        setColour(Slider::textBoxTextColourId,ink);
    }
    Font getComboBoxFont(ComboBox&) override { return misans(14); }
    Font getLabelFont(Label& item) override { return misans(item.getFont().getHeight()); }
    Font getPopupMenuFont() override { return misans(14); }
    void positionComboBoxText(ComboBox& box,Label& text) override {
        text.setBounds(10,0,box.getWidth()-34,box.getHeight()); text.setFont(misans(14)); text.setJustificationType(Justification::centredLeft);
    }
    void drawComboBox(Graphics& g,int w,int h,bool down,int,int,int,int,ComboBox&) override {
        glass(g,{.5f,.5f,static_cast<float>(w-1),static_cast<float>(h-1)},4,false,false);
        if(down) {g.setColour(Colours::black.withAlpha(.04f));g.fillRoundedRectangle(1,1,static_cast<float>(w-2),static_cast<float>(h-2),6);}
        const auto x=static_cast<float>(w-18), y=static_cast<float>(h)/2;
        line(g,x-4,y-2,x,y+2,quiet,1.2f); line(g,x,y+2,x+4,y-2,quiet,1.2f);
    }
    void drawButtonBackground(Graphics& g,Button& b,const Colour&,bool over,bool down) override {
        if (b.getName()=="tab") {
            if(over) {g.setColour(Colour(0xfff7f7f7));g.fillRect(b.getLocalBounds());}
            if(b.getToggleState()) {g.setColour(ink);g.fillRect(12,b.getHeight()-2,b.getWidth()-24,2);}
            return;
        }
        if (b.getName()=="segment") {
            if(b.getToggleState() || over || down) {
                g.setColour(b.getToggleState()?ink:Colour(0xfff0f0f0));
                g.fillRoundedRectangle(b.getLocalBounds().toFloat().reduced(1),3.f);
            }
            return;
        }
        if(over || down || b.getName()=="wire") glass(g,b.getLocalBounds().toFloat().reduced(.7f),4,false,false);
    }
    void drawButtonText(Graphics& g,TextButton& b,bool,bool) override {
        const auto selected=b.getToggleState();
        const auto colour=selected && b.getName()=="segment" ? Colours::white : (selected ? ink : quiet);
        label(g,b.getButtonText(),0,0,b.getWidth(),b.getHeight(),15,colour,selected,Justification::centred);
    }
    void drawLinearSlider(Graphics& g,int x,int y,int w,int h,float pos,float,float,Slider::SliderStyle,Slider&) override {
        const auto start=static_cast<float>(x), cy=static_cast<float>(y)+static_cast<float>(h)*.5f;
        g.setColour(Colour(0xffdddddd));g.fillRoundedRectangle(start,cy-1,static_cast<float>(w),2,1);
        g.setColour(Colour(0xff4b4b4b));g.fillRoundedRectangle(start,cy-1,std::max(0.f,pos-start),2,1);
        const FloatBox dot(pos-4.6f,cy-4.6f,9.2f,9.2f);
        g.setColour(ink);g.fillEllipse(dot);
    }
};

const std::array<int,7> whiteSteps {0,2,4,5,7,9,11};
bool black(int midi) { const auto p=midi%12; return std::find(whiteSteps.begin(),whiteSteps.end(),p)==whiteSteps.end(); }
String noteName(int note) { return MidiMessage::getMidiNoteName(note,true,true,4); }

class Piano : public Component {
public:
    explicit Piano(Processor& p):model(p) { setTitle(zh(u8"88 键钢琴键盘")); setMouseClickGrabsKeyboardFocus(false); }
    void paint(Graphics& g) override {
        const auto w=static_cast<float>(getWidth()), h=static_cast<float>(getHeight());
        const auto slot=w/52.f;
        const float top=18;
        std::array<bool,128> held {};
        for (auto& note:model.active) { const auto k=note.load(); if(k>=0 && k<128) held[static_cast<size_t>(k)]=true; }
        auto isOn=[&](int note){return held[static_cast<size_t>(note)] || sounding==note;};
        auto play=[&](int n) {
            for(int i=0;i<6;++i) { const auto base=roundToInt(model.value(Processor::wireStart+3*i)); if(n>=base && n<=base+24) return true; }
            return false;
        };
        int white=0;
        for(int n=21;n<=108;++n) {
            if(black(n)) continue;
            FloatBox k(static_cast<float>(white++)*slot+.45f,top,slot-.9f,h-top-1.f);
            g.setColour(isOn(n)?Colour(0xffd0d0d0):(play(n)?Colours::white:Colour(0xfff7f7f7)));
            g.fillRoundedRectangle(k,2.5f);
            g.setColour(play(n)?Colour(0xffc9c9c9):Colour(0xffe1e1e1));g.drawRoundedRectangle(k.reduced(.3f),2.5f,.65f);
            paintSwitch(g,n,k,false);
            if(n%12==0) label(g,noteName(n),roundToInt(k.getX())-2,roundToInt(h)-18,roundToInt(slot)+3,15,9,quiet,false,Justification::centred);
        }
        white=0;
        for(int n=21;n<=108;++n) {
            if(!black(n)) {++white;continue;}
            FloatBox k(white*slot-slot*.29f,top,slot*.58f,(h-top)*.61f);
            g.setColour(isOn(n)?Colour(0xff5a5a5a):(play(n)?Colour(0xff222222):Colour(0xff858585)));
            g.fillRoundedRectangle(k,2.1f);
            paintSwitch(g,n,k,true);
            
        }
    }
    void mouseDown(const MouseEvent& e) override { if(auto* parent=getParentComponent()) parent->grabKeyboardFocus(); choose(e.position); }
    void mouseDrag(const MouseEvent& e) override { choose(e.position); }
    void mouseUp(const MouseEvent&) override { release(); }
    void release() {
        if(sounding>=0) model.queueNote(sounding,false); sounding=-1; repaint();
    }
private:
    Processor& model;
    int sounding=-1;
    void paintSwitch(Graphics& g,int note,FloatBox key,bool dark) const {
        const auto action=model.keyswitchFor(note);
        if(action<0) return;
        const auto selected=std::any_of(model.activeArticulations.begin(),model.activeArticulations.end(),
            [action](const auto& current){return current.load(std::memory_order_relaxed)==action;});
        g.setColour(dark ? Colours::white : ink);
        const FloatBox marker(key.getCentreX()-2.4f,key.getBottom()-(dark ? 11.f : 25.f),4.8f,4.8f);
        if(selected) g.fillEllipse(marker);
        else g.drawEllipse(marker,.9f);
    }
    int hit(Point<float> p) const {
        if(p.x<0 || p.x>=getWidth() || p.y<18 || p.y>getHeight())return -1;
        const auto slot=static_cast<float>(getWidth())/52.f;
        int white=0, selected=-1;
        for(int n=21;n<=108;++n) {
            if(black(n)) {
                if(p.y<18+(getHeight()-18)*.61f && std::abs(p.x-white*slot)<slot*.29f) return n;
            } else if(static_cast<int>(p.x/slot)==white++) selected=n;
        }
        return selected;
    }
    void choose(Point<float> p) {
        const auto note=hit(p);
        if(note==sounding) return;
        release(); sounding=note;
        if(note>=0) model.queueNote(note,true);
        repaint();
    }
};


class Fretboard : public Component {
public:
    explicit Fretboard(Processor& p):model(p) {
        setTitle(zh(u8"指板与琴桥"));
        setMouseClickGrabsKeyboardFocus(false);
        for(int i=0;i<sb::pickupCount;++i)
            pickupPositions[i]=std::make_unique<ParameterAttachment>(
                *p.state.getParameter(Processor::id(Processor::pickupPositions[i])),[this](float){repaint();});
    }

    void paint(Graphics& g) override {
        paintBodyEdges(g);
        if(acousticBody()) paintSoundhole(g);
        paintNeck(g);
        paintHardware(g);
        const auto lastFret=geometry().frets;
        for(int f=0;f<=lastFret;++f) {
            const auto x=fret(f), edge=neckWidth(x)*.5f-1.f;
            line(g,x,centre()-edge,x,centre()+edge,f==0?Colour(0xff777777):Colour(0xffcccccc),f==0?2.f:1.f);
            const bool marked=f==3 || f==5 || f==7 || f==9 || f==12 || f==15 || f==17 || f==19 || f==21;
            if(f==0 || f==lastFret || (marked && f<=lastFret-2))
                label(g,String(f),roundToInt(x-10),roundToInt(centre()-neckWidth(x)*.5f)-24,20,17,11,quiet,false,Justification::centred);
            if(marked) {
                const auto mid=(x+fret(f-1))*.5f;
                g.setColour(Colour(0xffb9b9b9));g.fillEllipse(mid-2.4f,centre()-(f==12?11.f:2.4f),4.8f,4.8f);
                if(f==12)g.fillEllipse(mid-2.4f,centre()+6.2f,4.8f,4.8f);
            }
        }
        model.readIndicators(markers);
        for(int i=0;i<6;++i) {
            const auto base=roundToInt(model.value(Processor::wireStart+i*3));
            const auto frame=markers[static_cast<size_t>(i)];
            const auto sounding=static_cast<int>(frame>>sb::PerformanceIndicators::fretBits)-1;
            const auto recent=frame&sb::PerformanceIndicators::fretMask;
            const auto y=stringY(i,nutX), end=bridgeX()+9.f;
            label(g,noteName(base),3,roundToInt(y)-7,20,14,11,sounding>=0?ink:quiet,sounding>=0,Justification::centred);
            line(g,nutX-4.f,y,end,stringY(i,end),sounding>=0?ink:Colour(0xff929292),1.8f+(5-i)*.14f);
            for(int f=0;f<=lastFret;++f) {
                const auto ring=f==sounding;
                const auto dot=(recent&(std::uint32_t{1}<<f))!=0;
                if(!ring && !dot) continue;
                const auto x=f==0?fret(0)-3:(fret(f)+fret(f-1))*.5f;
                const auto activeY=stringY(i,x);
                if(ring) {
                    g.setColour(Colours::white);g.fillEllipse(x-6,activeY-6,12,12);
                    g.setColour(ink);g.drawEllipse(x-6,activeY-6,12,12,1.25f);
                }
                if(dot) {
                    g.setColour(ink);g.fillEllipse(x-2.8f,activeY-2.8f,5.6f,5.6f);
                }
            }
        }
        const auto slot=draggingPickup>=0 ? draggingPickup : pickupHot;
        if(slot>=0 && hasAdjustablePickup(slot)) paintPickupValue(g,slot);
    }
    bool hitTest(int x,int y) override {
        const Point<float> p(static_cast<float>(x),static_cast<float>(y));
        return onFingerboard(p) || hitPickup(p)>=0;
    }
    void mouseMove(const MouseEvent& e) override {
        pickupHot=hitPickup(e.position);
        setMouseCursor(pickupHot>=0 ? MouseCursor::LeftRightResizeCursor : MouseCursor::NormalCursor);
        repaint();
    }
    void mouseExit(const MouseEvent&) override { pickupHot=-1; repaint(); }
    void mouseDown(const MouseEvent& e) override {
        if(auto* parent=getParentComponent()) parent->grabKeyboardFocus();
        draggingPickup=hitPickup(e.position);
        if(draggingPickup>=0) {
            pickupDragOffset=e.position.x-pickupX(draggingPickup);
            pickupPositions[draggingPickup]->beginGesture();
            repaint();
            return;
        }
        play(e.position);
    }
    void mouseDrag(const MouseEvent& e) override {
        if(draggingPickup>=0) {
            if(!hasAdjustablePickup(draggingPickup)) {release();return;}
            const auto percent=100.f*(bridgeX()-e.position.x+pickupDragOffset)/scalePixels();
            pickupPositions[draggingPickup]->setValueAsPartOfGesture(jlimit(sb::minSensorPercent,maxPickupPosition(),percent));
            repaint();
        } else play(e.position);
    }
    void mouseUp(const MouseEvent& e) override {release();mouseMove(e);}
    void release() {
        if(draggingPickup>=0) {pickupPositions[draggingPickup]->endGesture();draggingPickup=-1;}
        if(current>=0) model.queueNote(current,false,string);
        current=-1;string=-1;
        repaint();
    }
private:
    static constexpr float neckStart=1.f, nutX=31.f;
    static constexpr float boardWidthMagnification=1.5f;
    Processor& model;
    sb::PerformanceIndicators::Frame markers{};
    std::array<std::unique_ptr<ParameterAttachment>,sb::pickupCount> pickupPositions;
    int current=-1,string=-1;
    int pickupHot=-1,draggingPickup=-1;
    float pickupDragOffset=0.f;

    const sb::FrontGeometry& geometry() const {
        return sb::frontGeometry[jlimit(0,3,roundToInt(model.value(Processor::body)))];
    }
    float scalePixels() const { return bridgeX()-nutX; }
    float drawX(float portion) const { return nutX+scalePixels()*portion; }
    float boardEnd() const { return drawX(geometry().fingerboardEnd); }
    float bridgeX() const { return static_cast<float>(getWidth())-10.f; }
    float maxPickupPosition() const { return sb::maxSensorPercent(roundToInt(model.value(Processor::body))); }
    float sensorX(float percent) const { return drawX(1.f-percent*.01f); }
    int pickupType(int i) const { return roundToInt(model.value(Processor::pickupTypes[i])); }
    float pickupPositionPercent(int i) const { return jmin(model.value(Processor::pickupPositions[i]),maxPickupPosition()); }
    float pickupX(int i) const { return sensorX(pickupPositionPercent(i)); }
    bool acousticBody() const { return model.value(Processor::body)<2.f; }
    bool stratBody() const { return roundToInt(model.value(Processor::body))==2; }
    bool hasAdjustablePickup(int i) const { return !acousticBody() && pickupType(i)<2; }
    int hitPickup(Point<float> point) const {
        int closest=-1;
        float distance=100.f;
        for(int i=0;i<sb::pickupCount;++i) {
            if(!hasAdjustablePickup(i)) continue;
            const auto local=point.transformedBy(pickupRotation(i).inverted());
            if(!pickupBounds(i).expanded(8,6).contains(local)) continue;
            const auto dx=std::abs(point.x-pickupX(i));
            if(dx<distance) { distance=dx; closest=i; }
        }
        return closest;
    }
    float centre() const { return 160.f; }
    float fret(int n) const { return drawX(1.f-static_cast<float>(std::exp2(-n/12.0))); }
    float neckWidth(float x) const {
        const auto& shape=geometry();
        const auto t=jlimit(0.f,1.f,(x-nutX)/(boardEnd()-nutX));
        return scalePixels()*boardWidthMagnification*jmap(t,shape.nutWidth,shape.endWidth);
    }
    float stringY(int i,float x) const {
        const auto t=jmax(0.f,(x-nutX)/(boardEnd()-nutX));
        const auto width=jmap(t,neckWidth(nutX),neckWidth(boardEnd()));
        return centre()+(2.5f-i)*width*.152f;
    }
    FloatBox pickupBounds(int i) const {
        const auto width=pickupType(i)==1 ? 34.f : 23.f;
        const auto halfHeight=neckWidth(pickupX(i))*.41f+5.f;
        return {pickupX(i)-width*.5f,centre()-halfHeight,width,2*halfHeight};
    }
    AffineTransform pickupRotation(int slot) const {
        if(!stratBody() || slot!=0 || pickupType(slot)!=0) return {};
        const auto width=stringY(0,pickupX(slot))-stringY(5,pickupX(slot));
        return AffineTransform::rotation(std::atan(.017f*scalePixels()/width),pickupX(slot),centre());
    }
    void paintNeck(Graphics& g) const {
        const auto y=centre(), left=neckWidth(neckStart)*.5f;
        const auto end=boardEnd(), right=neckWidth(end)*.5f;
        Path face;
        face.startNewSubPath(neckStart,y-left);
        face.lineTo(end-8.f,y-right);
        face.quadraticTo(end,y-right,end,y-right+7.f);
        face.lineTo(end,y+right-7.f);
        face.quadraticTo(end,y+right,end-8.f,y+right);
        face.lineTo(neckStart,y+left);
        face.closeSubPath();
        DropShadow(Colours::black.withAlpha(.044f),9,{0,4}).drawForPath(g,face);
        g.setColour(Colours::white);g.fillPath(face);
        g.setColour(hair);g.strokePath(face,PathStrokeType(1.f));
    }
    void paintSoundhole(Graphics& g) const {
        const auto r=geometry().holeDiameter*scalePixels()*.5f;
        const FloatBox opening(drawX(geometry().holePosition)-r,centre()-r,2*r,2*r);
        g.setColour(Colour(0xffc4c4c4));g.drawEllipse(opening.expanded(4),1.f);
        g.setColour(Colour(0xff292929));g.fillEllipse(opening);
    }
    void paintHardware(Graphics& g) const {
        bool piezo=false;
        for(int slot=0;slot<sb::pickupCount;++slot) {
            piezo|=pickupType(slot)==2;
            if(!hasAdjustablePickup(slot)) continue;
            const auto unit=pickupBounds(slot);
            const auto active=!stratBody() || sb::selectorConnects(roundToInt(model.value(Processor::pickupSelector)),slot);
            {
            Graphics::ScopedSaveState restore(g);
            g.addTransform(pickupRotation(slot));
            g.setColour(pickupHot==slot || draggingPickup==slot ? Colour(0xff242424) : (active ? Colour(0xff404040) : Colour(0xffababab)));
            g.fillRoundedRectangle(unit,4.f);
            g.setColour(Colour(0xffd5d5d5));
            const bool humbucker=pickupType(slot)==1;
            if(humbucker) {
                line(g,unit.getCentreX(),unit.getY()+3,unit.getCentreX(),unit.getBottom()-3,Colour(0xff686868));
                g.setColour(Colour(0xffd5d5d5));
            }
            for(int i=0;i<6;++i) {
                const auto y=stringY(i,pickupX(slot))-2.2f, x=unit.getCentreX()-2.2f;
                if(humbucker) {
                    const auto coilOffset=sb::halfCoilSpacing*scalePixels();
                    g.fillEllipse(x-coilOffset,y,4.4f,4.4f);g.fillEllipse(x+coilOffset,y,4.4f,4.4f);
                }
                else g.fillEllipse(x,y,4.4f,4.4f);
            }
            }
            const char* positions[]{u8"桥",u8"中",u8"颈"};
            const auto name=stratBody() ? zh(positions[slot]) : String(slot+1);
            label(g,name,roundToInt(unit.getCentreX())-12,roundToInt(unit.getBottom())+4,
                  24,14,11,quiet,false,Justification::centred);
        }
        const auto x=bridgeX(), y=centre();
        const auto half=neckWidth(x)*.41f+6.f;
        g.setColour(acousticBody()?Colour(0xff383838):Colour(0xffdddddd));
        g.fillRoundedRectangle(x-8,y-half,17,2*half,3.f);
        line(g,x,y-half+4,x,y+half-4,acousticBody()?Colours::white:Colour(0xff777777),1.5f);
        if(!acousticBody() && piezo)
            line(g,x-4,y-half+5,x-4,y+half-5,ink,2.f);
    }
    void paintBodyEdges(Graphics& g) const {
        const Colour colour(0xffc5c5c5);
        for(int side=0;side<2;++side) {
            const auto& trace=geometry().shoulder[side];
            const auto direction=side==0 ? -1.f : 1.f;
            const auto endY=side==0 ? 5.f : static_cast<float>(getHeight())-3.f;
            const auto startY=centre()+direction*(neckWidth(drawX(trace[0].along))*.5f-.5f);
            const auto point=[&](int i) {
                const auto& p=trace[jlimit(0,9,i)];
                const auto t=(p.outward-trace[0].outward)/(trace[9].outward-trace[0].outward);
                return Point<float>{drawX(p.along),jmap(t,startY,endY)};
            };
            Path path;
            const auto first=point(0);
            path.startNewSubPath(first);
            for(int i=0;i<9;++i) {
                const auto p=point(i), next=point(i+1);
                path.cubicTo(p+(next-point(i-1))*(1.f/6.f),
                             next-(point(i+2)-p)*(1.f/6.f),next);
            }
            ColourGradient fade(colour,first,colour.withAlpha(0.f),{first.x,endY},false);
            fade.addColour(.31,colour);
            fade.addColour(.61,colour.withAlpha(.68f));
            fade.addColour(.83,colour.withAlpha(.29f));
            g.setGradientFill(fade);
            g.strokePath(path,PathStrokeType(1.08f,PathStrokeType::curved,PathStrokeType::rounded));
        }
    }
    void paintPickupValue(Graphics& g,int slot) const {
        const auto x=roundToInt(pickupX(slot));
        const auto top=pickupBounds(slot).getY();
        label(g,String(roundToInt(pickupPositionPercent(slot)))+"%",x-30,roundToInt(top)-31,60,19,13,ink,true,Justification::centred);
        line(g,sensorX(maxPickupPosition()),top-7,sensorX(sb::minSensorPercent),top-7,hair);
        line(g,static_cast<float>(x),top-10,static_cast<float>(x),top-4,ink,1.2f);
    }
    bool onFingerboard(Point<float> p) const {
        return p.x>=neckStart && p.x<=boardEnd() && std::abs(p.y-centre())<=neckWidth(p.x)*.5f;
    }
    void play(Point<float> p) {
        if(!onFingerboard(p)) return;
        int i=5;
        while(i>0 && p.y>(stringY(i,p.x)+stringY(i-1,p.x))*.5f)--i;
        int f=0;
        while(f<geometry().frets && fret(f)<p.x)++f;
        const auto note=roundToInt(model.value(Processor::wireStart+3*i))+f;
        if(i==string && note==current)return;
        if(i==string && current>=0) {
            const auto previous=current;
            current=note;model.queueNote(note,true,i);model.queueNote(previous,false,i);
        } else {release();string=i;current=note;model.queueNote(note,true,i);}
    }
};


class Controls final : public Component, private Timer {
public:
    explicit Controls(Processor& p):model(p),piano(p),board(p) {
        setLookAndFeel(&look);setWantsKeyboardFocus(true);
        for(int i=0;i<3;++i) {
            auto& b=tabs[i]; b.setName("tab"); b.setButtonText(zh(tabNames[i]));b.setBounds(26+i*108,11,101,43);
            b.setWantsKeyboardFocus(false);b.onClick=[this,i]{select(i);grabKeyboardFocus();};addAndMakeVisible(b);
        }
        presets.setBounds(787,16,173,33);presets.setTitle(zh(u8"乐器预设"));
        const auto names=Processor::options(Processor::body);
        for(int index:{2,0,1,3}) presets.addItem(index==2 ? String("Stratocaster SSS") : names[index],index+1);
        presets.setSelectedId(model.preset.load()+1,dontSendNotification);
        presets.onChange=[this]{if(presets.getSelectedId()>0)model.applyPreset(presets.getSelectedId()-1);};
        addAndMakeVisible(presets);
        board.setBounds(31,53,1060,370);addChildComponent(board);
        piano.setBounds(29,539,1062,99);addAndMakeVisible(piano);
        addSlider(0,Processor::variation,u8"重复变化",36,373,231,"%");
        addSlider(0,Processor::position,u8"拨弦位置",306,373,231,"%");
        addSlider(0,Processor::hardness,u8"拨片硬度",576,373,231,"%");
        addSlider(0,Processor::mute,u8"手掌闷音",846,373,231,"%");
        addSegment(Processor::playing,u8"演奏方式",36,434,231);
        addSegment(Processor::direction,u8"拨弦方向",306,434,231);
        addSegment(Processor::pickupSelector,u8"拾音档位",576,434,501);
        addSlider(1,Processor::attack,u8"起音 A",37,312,158," ms");
        addSlider(1,Processor::decay,u8"衰减 D",224,312,158," ms");
        addSlider(1,Processor::sustain,u8"维持 S",411,312,158,"%");
        addSlider(1,Processor::naturalLength,u8"自然释放 R",598,312,158," ms");
        const char* switches[]{u8"手动制音",u8"自动连奏",u8"每音拨弦",u8"交替拨弦",u8"下拨",u8"上拨"};
        for(int i=0;i<static_cast<int>(std::size(switches));++i)
            addChoice(1,Processor::keyswitchStart+Processor::firstArticulation+i,switches[i],37+248*(i%3),386+60*(i/3),222);
        addSlider(1,Processor::gain,u8"总输出",804,104,268," dB");
        addSlider(1,Processor::velocity,u8"键盘力度",804,166,268,"%");
        addSlider(1,Processor::bendRange,u8"弯音范围",804,228,268,zh(u8" 半音"));
        addSlider(1,Processor::manualDampLength,u8"手动制音长度",804,295,268," ms");
        addSlider(1,Processor::velocityCurve,u8"力度曲线",804,362,268,"");
        addChoice(2,Processor::body,u8"琴体",804,95,268);
        addChoice(2,Processor::bridge,u8"琴桥",804,148,268);
        for(int slot=0;slot<sb::pickupCount;++slot) {
            const auto y=pickupRowY(slot);
            addChoice(2,Processor::pickupTypes[slot],"",810,y-10,94);
            positionSliders[slot]=&addSlider(2,Processor::pickupPositions[slot],"",915,y+12,71,"%");
            levelSliders[slot]=&addSlider(2,Processor::pickupLevels[slot],"",996,y+12,76,"%");
        }
        sensorRange=std::make_unique<ParameterAttachment>(*model.state.getParameter(Processor::id(Processor::body)),
            [this](float body) {
                for(int i=0;i<sb::pickupCount;++i) {
                    positionSliders[i]->setRange(sb::minSensorPercent,sb::maxSensorPercent(roundToInt(body)),1.0);
                    positionSliders[i]->setValue(model.value(Processor::pickupPositions[i]),dontSendNotification);
                }
            });
        sensorRange->sendInitialUpdate();
        addSlider(2,Processor::mix,u8"拾音 / 琴体",804,405,268,"%");
        addSlider(2,Processor::coupling,u8"弦间耦合",804,453,268,"%");
        addSlider(2,Processor::scale,u8"有效弦长",804,501,268," mm");
        for(int i=0;i<6;++i) {
            const int wire=5-i, j=Processor::wireStart+wire*3, y=130+i*53;
            makeTune(i*2,j,-1,135,y);makeTune(i*2+1,j,1,221,y);
            addChoice(2,j+1,"",273,y-19,173);
            addSlider(2,j+2,"",475,y-12,100,"");
        }
        select(0);startTimerHz(24);
    }
    ~Controls() override { stopTimer(); setLookAndFeel(nullptr); }
    void paint(Graphics& g) override {
        g.fillAll(Colours::white);
        line(g,28,65,1092,65,Colour(0xffededed));
        const auto meter=std::sqrt(model.output.load());
        for(int i=0;i<12;++i) {
            const auto x=978+i*8.f;
            g.setColour(meter*12.f>i ? Colour(0xff292929) : Colour(0xffe0e0e0));g.fillRoundedRectangle(x,26,5,15,1.3f);
        }
        if(page!=0) line(g,780,96,780,462,Colour(0xffececec));
        line(g,28,534,1092,534,Colour(0xffe4e4e4));
        if(page==1) {
            paintEnvelope(g);
            label(g,zh(u8"演奏键位"),37,353,150,20,14,ink,true);
        }
        if(page==2) { paintWires(g); paintPickupControls(g); }
        for(const auto& control:sliders) if(control.page==page && control.name.isNotEmpty()) {
            const auto y=control.slider->getY()-20, x=control.slider->getX(), w=control.slider->getWidth();
            label(g,control.name,x,y,w/2,18,14,quiet);
            const auto value=control.slider->getValue();
            label(g,String(value,control.parameter==Processor::gain && std::fmod(value,1.)!=0 ? 1:0)+control.units,
                  x+w/2,y,w/2,18,15,ink,true,Justification::centredRight);
        }
        for(const auto& s:segments) if(segmentVisible(s)) {
            label(g,s.name,s.bounds.getX(),s.bounds.getY()-23,s.bounds.getWidth(),19,14,quiet);
            g.setColour(hair);g.drawRoundedRectangle(s.bounds.toFloat(),4,1.f);
        }
        for(const auto& c:combos) if(c.page==page && c.name.isNotEmpty()) {
            label(g,c.name,c.combo->getX(),c.combo->getY()-19,c.combo->getWidth(),17,14,quiet);
            if(c.parameter>=Processor::keyswitchStart && c.parameter<Processor::legacyStringModel) {
                const auto action=c.parameter-Processor::keyswitchStart;
                for(const auto& current:model.activeArticulations) if(current.load(std::memory_order_relaxed)==action) {
                    g.setColour(ink);g.fillEllipse(static_cast<float>(c.combo->getRight()-8),static_cast<float>(c.combo->getY()-13),5,5);
                }
            }
        }
    }
    void focusLost(FocusChangeType) override { releaseKeys(); }
    bool keyPressed(const KeyPress& key) override {
        if(key==KeyPress::escapeKey) {piano.release();board.release();releaseKeys();model.allOff();return true;}
        return updateKeys();
    }
    bool keyStateChanged(bool) override {return updateKeys();}
private:
    using SliderBind=AudioProcessorValueTreeState::SliderAttachment;
    using ComboBind=AudioProcessorValueTreeState::ComboBoxAttachment;
    struct SliderControl { int page,parameter; String name,units; std::unique_ptr<Slider> slider; std::unique_ptr<SliderBind> bind; };
    struct ComboControl { int page, parameter; String name; std::unique_ptr<ComboBox> combo; std::unique_ptr<ComboBind> bind; };
    static constexpr const char* tabNames[] {u8"指板",u8"基础设置",u8"结构设置"};
    static constexpr const char* computerKeys="ZSXDCVGBHNJM";
    Processor& model;
    Look look;
    Piano piano;
    Fretboard board;
    std::array<TextButton,3> tabs;
    ComboBox presets;
    std::array<TextButton,12> tuningButtons;
    std::vector<SliderControl> sliders;
    std::array<Slider*,sb::pickupCount> positionSliders {},levelSliders {};
    std::unique_ptr<ParameterAttachment> sensorRange;
    std::vector<ComboControl> combos;
    struct Segment {
        int id;
        String name;
        Rectangle<int> bounds;
        std::vector<std::unique_ptr<TextButton>> items;
        std::unique_ptr<ParameterAttachment> attachment;
    };
    std::vector<Segment> segments;
    std::array<bool,12> computer {};
    int page=0;
    Slider& addSlider(int to,int id,const char* title,int x,int y,int width,String suffix) {
        auto slider=std::make_unique<Slider>(Slider::LinearHorizontal,Slider::NoTextBox);
        slider->setTitle(zh(title));slider->setBounds(x,y,width,27);slider->setMouseClickGrabsKeyboardFocus(false);
        addChildComponent(*slider);
        auto attach=std::make_unique<SliderBind>(model.state,Processor::id(id),*slider);
        auto& control=*slider;
        sliders.push_back({to,id,zh(title),suffix,std::move(slider),std::move(attach)});
        return control;
    }
    void addChoice(int to,int id,const char* title,int x,int y,int width) {
        auto combo=std::make_unique<ComboBox>();
        for(const auto& option:Processor::options(id)) combo->addItem(option,combo->getNumItems()+1);
        combo->setTitle(zh(title));combo->setBounds(x,y+19,width,29);addChildComponent(*combo);
        auto attach=std::make_unique<ComboBind>(model.state,Processor::id(id),*combo);
        combos.push_back({to,id,zh(title),std::move(combo),std::move(attach)});
    }
    void addSegment(int id,const char* title,int x,int y,int w) {
        Segment segment{id,zh(title),{x,y,w,31},{},{}};
        const auto options=Processor::options(id);
        for(int i=0;i<options.size();++i) {
            auto button=std::make_unique<TextButton>(options[i]);
            button->setName("segment");button->setWantsKeyboardFocus(false);
            button->setClickingTogglesState(true);
            button->setRadioGroupId(id+1000,dontSendNotification);
            button->setBounds(x+w*i/options.size()+1,y+1,w*(i+1)/options.size()-w*i/options.size()-2,29);
            button->onClick=[this,id,i]{model.setValue(id,static_cast<float>(i));};
            addAndMakeVisible(*button);segment.items.push_back(std::move(button));
        }
        segments.push_back(std::move(segment));
        auto& binding=segments.back().attachment;
        binding=std::make_unique<ParameterAttachment>(*model.state.getParameter(Processor::id(id)),
            [this,id](float value) {
                const auto target=std::find_if(segments.begin(),segments.end(),
                    [id](const auto& candidate) {return candidate.id==id;});
                if(target==segments.end()) return;
                const auto index=roundToInt(value);
                for(int i=0;i<static_cast<int>(target->items.size());++i)
                    target->items[static_cast<size_t>(i)]->setToggleState(index==i,dontSendNotification);
            });
        binding->sendInitialUpdate();
    }
    void makeTune(int index,int id,int step,int x,int y) {
        auto& b=tuningButtons[static_cast<size_t>(index)];
        b.setName("wire");b.setButtonText(step<0?zh(u8"−"):"+");b.setBounds(x,y+1,31,27);
        b.setWantsKeyboardFocus(false);b.onClick=[this,id,step]{model.setValue(id,model.value(id)+step);};addChildComponent(b);
    }
    void select(int index) {
        page=index;
        for(int i=0;i<3;++i) tabs[static_cast<size_t>(i)].setToggleState(i==page,dontSendNotification);
        for(auto& c:sliders)c.slider->setVisible(c.page==page);
        for(auto& c:combos)c.combo->setVisible(c.page==page);
        for(auto& b:tuningButtons)b.setVisible(page==2);
        syncSegments();
        syncPickupControls();
        if(page!=0)board.release();board.setVisible(page==0);repaint();
    }
    bool segmentVisible(const Segment& segment) const {
        return page==0 && (segment.id!=Processor::pickupSelector || roundToInt(model.value(Processor::body))==2);
    }
    void syncSegments() {
        for(auto& segment:segments) for(auto& button:segment.items) button->setVisible(segmentVisible(segment));
    }
    static int pickupRowY(int i) { return 230+48*i; }
    void syncPickupControls() {
        for(int i=0;i<sb::pickupCount;++i) {
            const auto type=roundToInt(model.value(Processor::pickupTypes[i]));
            positionSliders[i]->setVisible(page==2 && type<2);
            levelSliders[i]->setVisible(page==2 && type<sb::disabledPickup);
        }
    }
    void paintPickupControls(Graphics& g) {
        label(g,zh(u8"拾音器"),810,204,93,17,13,ink,true);
        label(g,zh(u8"位置"),916,204,70,17,13,quiet);
        label(g,zh(u8"电平"),997,204,75,17,13,quiet);
        for(int i=0;i<sb::pickupCount;++i) {
            const auto y=pickupRowY(i);
            const char* positions[]{u8"桥",u8"中",u8"颈"};
            const auto name=roundToInt(model.value(Processor::body))==2 ? zh(positions[i]) : String(i+1);
            label(g,name,791,y+10,15,20,12,quiet);
            const auto percent=[](const Slider* slider) {
                return slider->isVisible() ? String(roundToInt(slider->getValue()))+"%" : zh(u8"—");
            };
            label(g,percent(positionSliders[i]),919,y,65,16,12,ink,false,Justification::centred);
            label(g,percent(levelSliders[i]),998,y,72,16,12,ink,false,Justification::centred);
        }
    }
    void paintWires(Graphics& g) {
        const char* headers[]={u8"弦",u8"定弦",u8"材质",u8"弦径",u8"参考张力"};
        const int columns[]={45,158,273,475,631};
        for(int i=0;i<5;++i) label(g,zh(headers[i]),columns[i],91,110,19,13,quiet,true);
        line(g,39,119,756,119);
        for(int i=0;i<6;++i) {
            const int wire=5-i,j=Processor::wireStart+wire*3,y=130+i*53;
            const sb::Wire specification{roundToInt(model.value(j)),roundToInt(model.value(j+1)),model.value(j+2)};
            label(g,String(i+1),47,y,35,28,15,ink,true);
            label(g,noteName(specification.note),163,y,58,28,14,ink,false,Justification::centred);
            label(g,String(specification.gauge*.001f,4)+zh(u8"″"),585,y,51,28,13,quiet);
            const auto tension=sb::FixedString::tuned(specification,model.value(Processor::scale)*.001f,
                                                    sb::hertz(specification.note)).tension;
            label(g,String(tension,0)+" N",631,y,100,28,14);
            line(g,39,168+i*53,756,168+i*53,Colour(0xffeeeeee));
        }
    }
    void paintEnvelope(Graphics& g) {
        const FloatBox panel(35,98,722,184);
        glass(g,panel,6,false,false);
        const FloatBox inner=panel.reduced(20,19);
        for(int i=1;i<9;++i)line(g,inner.getX()+inner.getWidth()*i/9.f,inner.getY(),inner.getX()+inner.getWidth()*i/9.f,inner.getBottom(),Colour(0xffe6e6e6));
        for(int i=1;i<5;++i)line(g,inner.getX(),inner.getY()+inner.getHeight()*i/5.f,inner.getRight(),inner.getY()+inner.getHeight()*i/5.f,Colour(0xffe6e6e6));
        const float a=std::sqrt(model.value(Processor::attack)+1)*9.f+18;
        const float d=std::sqrt(model.value(Processor::decay)+1)*9.f+24;
        const float r=std::sqrt(model.value(Processor::naturalLength)+1)*9.f+26;
        const float h=200.f;
        const auto factor=inner.getWidth()/(a+d+h+r);
        const auto y=inner.getBottom()-inner.getHeight()*model.value(Processor::sustain)*.01f;
        const Point<float> p0{inner.getX(),inner.getBottom()},p1{p0.x+a*factor,inner.getY()},p2{p1.x+d*factor,y},
            p3{p2.x+h*factor,y},p4{inner.getRight(),inner.getBottom()};
        Path path;path.startNewSubPath(p0);path.lineTo(p1);path.lineTo(p2);path.lineTo(p3);
        for(int i=1;i<=32;++i) {
            const auto t=i/32.f;
            const auto residual=static_cast<float>(sb::Envelope::releaseGain(t));
            path.lineTo(p3.x+(p4.x-p3.x)*t,p4.y-(p4.y-p3.y)*residual);
        }
        auto fill=path;fill.closeSubPath();g.setColour(Colour(0xfff3f3f3));g.fillPath(fill);
        g.setColour(ink);g.strokePath(path,PathStrokeType(1.7f,PathStrokeType::curved,PathStrokeType::rounded));
        for(auto p:{p1,p2,p3}) {g.setColour(Colours::white);g.fillEllipse(p.x-4,p.y-4,8,8);g.setColour(ink);g.drawEllipse(p.x-4,p.y-4,8,8,1);}
    }
    bool updateKeys() {
        bool found=false;
        for(int i=0;i<static_cast<int>(computer.size());++i) {
            const auto c=static_cast<size_t>(i);const auto down=KeyPress::isKeyCurrentlyDown(computerKeys[c]);
            if(down!=computer[c]) {computer[c]=down;model.queueNote(48+i,down);}
            found|=down;
        }
        return found;
    }
    void releaseKeys() {
        for(int i=0;i<static_cast<int>(computer.size());++i)
            if(computer[static_cast<size_t>(i)]) {computer[static_cast<size_t>(i)]=false;model.queueNote(48+i,false);}
    }
    void timerCallback() override {
        presets.setSelectedId(model.preset.load()+1,dontSendNotification);
        if(page==0) syncSegments();
        if(page==2) syncPickupControls();
        repaint();piano.repaint();if(page==0)board.repaint();
    }
};

class Editor final : public AudioProcessorEditor {
public:
    explicit Editor(Processor& proc):AudioProcessorEditor(proc),surface(proc) {
        addAndMakeVisible(surface);surface.setBounds(0,0,designWidth,designHeight);
        setResizable(true,true);
        setResizeLimits(800,472,1680,992);
        if(auto* constraint=getConstrainer())constraint->setFixedAspectRatio(static_cast<double>(designWidth)/designHeight);
        setSize(1064,628);
    }
    void resized() override {
        const auto scale=std::min(getWidth()/static_cast<float>(designWidth),getHeight()/static_cast<float>(designHeight));
        surface.setTransform(AffineTransform::scale(scale).translated((getWidth()-designWidth*scale)*.5f,(getHeight()-designHeight*scale)*.5f));
    }
    void paint(Graphics& g) override {g.fillAll(Colours::white);}
private:
    Controls surface;
};
}
juce::AudioProcessorEditor* Processor::createEditor() {return new Editor(*this);}





