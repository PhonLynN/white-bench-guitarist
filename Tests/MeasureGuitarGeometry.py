
"""Compare measured headstock-left 1200px front crops with the previous illustration."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

# Pixel landmarks read on the manufacturer's front-view crop.
# Nut and saddle denote the string terminations (excluding pins and tailpieces).
PHOTO = {
    "steel": ("Martin D-28", 175, 943, 716, 200, 51, 64, 20, 14, (778, 119), ()),
    "classical": ("Cordoba C5", 183, 996, 717, 236, 64, 82, 19, 12, (767, 110), ()),
    "solid": ("Fender Standard Stratocaster", 220, 1033, 809, 195, 51, 66, 21, None, None, (834, 907, 974)),
    "hollow": ("Epiphone ES-335", 190, 922, 728, 239, 48, 65, 22, None, None, (755, 878)),
}
FRONT_IMAGES = {
    "steel": ("https://www.martinguitar.com/dw/image/v2/bgjt_prd/on/demandware.static/-/Sites-martin-master-catalog/default/dwd58bd1b3/images/D-28/Y25D28/Y25D28_f.jpg?sh=1600&sm=fit&sw=1600", 90),
    "classical": ("https://cordobaguitars.com/data/6/0a0004d1005469d54754a9ca4/image/jpeg", 180),
    "solid": ("https://uk.fender.com/cdn/shop/files/0266240560_fen_ins_frt_1_rr_ca66060c-13e7-46ba-92e0-a208ec6bf657.png?v=1740047872&width=1445", 180),
    "hollow": ("https://www.gibson.com/cdn/shop/files/EIES335VSNH1_3_Front.png?v=1746027949&width=1445", 90),
}
# First rows outside the neck heel or board in each normalized front crop.
# The D-28 photo shows a portion of the heel underneath the front face. Use
# its unobstructed upper edge for the symmetric soundboard outline.
SHOULDER_START = {"steel": (30,), "classical": (42,42), "solid": (34,34), "hollow": (34,34)}

def fetch_crops(root):
    root.mkdir(parents=True, exist_ok=True)
    for name,(url,rotation) in FRONT_IMAGES.items():
        dest=root/f"{name}.png"
        if dest.exists():
            continue
        request=Request(url, headers={"User-Agent":"Mozilla/5.0"})
        with urlopen(request,timeout=25) as reply:
            source=Image.open(BytesIO(reply.read())).convert("RGBA").rotate(rotation,expand=True)
        pixels=np.asarray(source)
        translucent=np.count_nonzero(pixels[:,:,3]==0) > pixels.shape[0]*pixels.shape[1]*.1
        foreground=pixels[:,:,3]>130 if translucent else np.min(pixels[:,:,:3],axis=2)<200
        y0,x0=np.argwhere(foreground).min(axis=0)
        y1,x1=np.argwhere(foreground).max(axis=0)+1
        source=source.crop((x0,y0,x1,y1))
        white=Image.new("RGBA",source.size,"white")
        white.alpha_composite(source)
        white.convert("RGB").resize((1200,round(1200*source.height/source.width)),
                                     Image.Resampling.LANCZOS).save(dest)

def measure(key, root):
    name,nut,saddle,end,axis,nut_width,end_width,frets,join,hole,pickups=PHOTO[key]
    image=np.asarray(Image.open(root/f"{key}.png").convert("RGB"))
    if image.shape[1] != 1200:
        raise ValueError(f"{key}: expected the calibrated 1200 px crop")
    mask=np.min(image,axis=2)<186
    length=saddle-nut
    relative=lambda x: round(float((x-nut)/length),5)
    tail=np.flatnonzero(np.count_nonzero(mask,axis=0)>24)[-1]
    # Keep half the measured increase in width, centered on the measured mean.
    mean=(nut_width+end_width)*.5
    widths=[round((mean+(w-mean)*.5)/length,5) for w in (nut_width,end_width)]
    # Scan the first body pixel above and below the strings, ignoring fretboard wood.
    outlines=[]
    x0=round(nut+length*.43)
    outside=np.abs(np.arange(mask.shape[0])-axis)>end_width*.65
    body_head=x0+np.flatnonzero(np.count_nonzero(mask[outside,x0:],axis=0)>14)[0]
    for side, first_offset in zip((-1,1),SHOULDER_START[key]):
        points=[]
        for offset in np.linspace(first_offset,length*.155,9):
            y=round(axis+side*offset)
            leading=[]
            for row in mask[y-1:y+2,x0:]:
                transitions=np.diff(np.r_[False,row,False].astype(int))
                starts=np.flatnonzero(transitions==1)
                ends=np.flatnonzero(transitions==-1)
                candidates=starts[ends-starts>12]
                if len(candidates):
                    leading.append(x0+candidates[0])
            if len(leading)<3:
                raise ValueError(f"{key}: cannot measure shoulder at y={y}")
            points.append([relative(np.median(leading)),round(offset/length,5)])
        first, second=points[:2]
        join_width=widths[0]+(widths[1]-widths[0])*first[0]/relative(end)
        # Connect the measured curve to the displayed fingerboard edge along the
        # tangent of the first visible part of the outline.
        join=join_width*.5
        tangent=(second[0]-first[0])/(second[1]-first[1])
        x=first[0]+float(np.clip((join-first[1])*tangent,-.015,.015))
        outlines.append([[round(x,5),round(join,5)],*points])
    if key=="steel":
        outlines=[outlines[0],outlines[0]]
    if key=="classical":
        averaged=[[round((top[0]+bottom[0])*.5,5),top[1]]
                  for top,bottom in zip(*outlines)]
        outlines=[averaged,averaged]
    return {
        "key":key,"source":name,"frets":frets,"joinFret":join,
        "fingerboardEnd":relative(end),"bodyEnd":relative(tail),"bodyHead":relative(body_head),
        "bodyLength":round(float((tail-body_head)/length),5),"nutWidth":widths[0],"endWidth":widths[1],
        "measuredNutWidth":round(nut_width/length,5),"measuredEndWidth":round(end_width/length,5),
        "holePosition":relative(hole[0]) if hole else 0,"holeDiameter":round(hole[1]/length,5) if hole else 0,
        "pickupPositions":[relative(p) for p in pickups],"outlines":outlines
    }


def write_header(destination, measured):
    rows=[]
    for body in measured:
        shape=", ".join(f"{body[k]:.5f}f" for k in
                        ("fingerboardEnd","nutWidth","endWidth","holePosition","holeDiameter"))
        curves=["{"+", ".join(f"{{{x:.5f}f, {y:.5f}f}}" for x,y in trace)+"}"
                for trace in body["outlines"]]
        rows.append(f'    {{{body["frets"]}, {shape},\n     {{'+",\n      ".join(curves)+"}}")
    destination.write_text("""#pragma once

namespace sb {
struct GeometryPoint { float along, outward; };
struct FrontGeometry {
    int frets;
    float fingerboardEnd, nutWidth, endWidth, holePosition, holeDiameter;
    GeometryPoint shoulder[2][10];
};

// Front-photo measurements, in units of nut-to-saddle length.
// Order: Martin D-28, Cordoba C5, Fender Standard Stratocaster, Epiphone ES-335.
inline constexpr FrontGeometry frontGeometry[4] {
"""+",\n".join(rows)+"\n};\n}\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops",type=Path)
    parser.add_argument("--fetch",action="store_true",help="Download and normalize the manufacturer front photos")
    parser.add_argument("--json",type=Path)
    parser.add_argument("--header",type=Path)
    args=parser.parse_args()
    if args.fetch:
        fetch_crops(args.crops)
    measured=[measure(key,args.crops) for key in PHOTO]
    if args.json:
        args.json.write_text(json.dumps(measured,indent=2),encoding="utf-8")
    if args.header:
        write_header(args.header,measured)
    print("All dimensions are divided by the nut-to-saddle scale length.")
    print("Previous interface: fingerboard end 0.765, width 0.097; soundhole center 0.872.")
    for p in measured:
        row=f"{p['key']:9s} frets {p['frets']:2d}  fingerboard end {p['fingerboardEnd']:.3f}  "
        row+=f"body length {p['bodyLength']:.3f}  body tail {p['bodyEnd']:.3f}  neck {p['nutWidth']:.3f} to {p['endWidth']:.3f}"
        if p["holeDiameter"]:
            row+=f"  soundhole {p['holePosition']:.3f}, diameter {p['holeDiameter']:.3f}"
        else:
            row+="  pickups "+", ".join(f"{x:.3f}" for x in p["pickupPositions"])
        print(row)

