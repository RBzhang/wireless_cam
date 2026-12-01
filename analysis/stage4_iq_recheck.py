"""Recompute only Stage-3 IQ metrics affected by its single-scale time map.

All complex samples are DDC'd at the capture-specific refined IF before any
phase or amplitude measurement. This writes Stage-4 counterparts only.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from iq_spectrum import FS,SELECTED,PATTERNS
from stage3_iq import baseband,byte_indices
from stage3_iq_models import train,cal_lut,score
from stage3_models import snake,predict,ridge,TAPS
from stage4_iq import map_samples

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analog_v2_protocol import BARKER7,chip_pixels_for_rate

DEST=OUT/"stage4"


def load_capture(rate,kind,num,timing,markers,cal):
    folder=(DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ" if kind=="reds" else
            DATA/"IQ_test"/f"{rate}K_test_IQ")
    stem=folder/f"received_analog_v2_{num:04d}"
    x=snake(load_gray(DATA/"GT_320x240"/SELECTED[num-1] if kind=="reds" else
                           DATA/"test_patterns_320x240"/PATTERNS[num-1]))/255
    iq=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
    a=timing.loc[(rate,kind,num)]
    m=markers.loc[(rate,kind,num)].sort_values("group")
    byte=np.r_[0,m.marker_byte.to_numpy(dtype=float)]
    sample=np.r_[a.header_sample,m.marker_used_sample.to_numpy(dtype=float)]
    pixel,_=byte_indices(rate)
    center=np.rint(map_samples(pixel.astype(float)+.5,byte,sample)).astype(np.int64)
    spp=FS/(rate*1000)
    n=max(1,int(round(.2*spp)))
    y=sum(baseband(iq,center+k,a.refined_if_hz) for k in range(-n,n+1))/(2*n+1)
    lo=cal.loc[(rate,kind,num,0)];hi=cal.loc[(rate,kind,num,255)]
    z0=complex(lo.complex_real,lo.complex_imag)
    z1=complex(hi.complex_real,hi.complex_imag)
    if abs(z1-z0)<1e-8:raise ValueError((rate,kind,num,"weak calibration"))
    return x,(y-z0)/(z1-z0),iq,byte,sample,a.refined_if_hz


def corrected_markers(rate,kind,num,iq,byte,sample,freq):
    out=[];chip=chip_pixels_for_rate(rate*1000)
    for group,start in enumerate(byte[1:]):
        high=[];low=[]
        for k,v in enumerate(BARKER7):
            u=float(map_samples(start+(k+.25)*chip,byte,sample))
            w=float(map_samples(start+(k+.75)*chip,byte,sample))
            idx=np.arange(int(round(u)),int(round(w)),dtype=np.int64)
            z=baseband(iq,idx,freq).mean()
            (high if v>0 else low).append(z)
        h=np.mean(high);l=np.mean(low)
        out.append(dict(rate_ksps=rate,kind=kind,number=num,group=group,
                        contrast_amplitude=abs(h-l),
                        contrast_phase_rad=np.angle(h*np.conj(l)),
                        high_real=h.real,high_imag=h.imag,low_real=l.real,low_imag=l.imag))
    return out


def run():
    DEST.mkdir(exist_ok=True)
    timing=pd.read_csv(DEST/"ddc_verification.csv").set_index(["rate_ksps","kind","number"])
    markers=pd.read_csv(DEST/"marker_timing.csv").set_index(["rate_ksps","kind","number"]).sort_index()
    cal=pd.read_csv(OUT/"stage3"/"iq_gray_response.csv").set_index(["rate_ksps","kind","number","gray"])
    rows=[];marker_rows=[];params={}
    for rate in RATES:
        x,y,iq,byte,sample,freq=load_capture(rate,"pattern",5,timing,markers,cal)
        marker_rows+=corrected_markers(rate,"pattern",5,iq,byte,sample,freq)
        bias=np.mean(y[:120]-x[:120]);lut=cal_lut(x,y)
        fitted={}
        for model,z in (("fir",None),("hammerstein",lut)):
            G,b=train(x,y,z);options=[]
            for taps in TAPS:
                c=ridge(G[:taps+2,:taps+2],b[:taps+2])
                v=lut[np.rint(x[120:]*255).astype(np.uint8)] if z is not None else x[120:]
                p=predict(v,c)
                options.append((float(np.mean(abs(y[120:]-p)**2)),taps,c))
            _,taps,c=min(options,key=lambda a:a[0]);fitted[model]=(taps,c)
            params[f"rate_{rate}_{model}_coeff"]=c
            params[f"rate_{rate}_{model}_impulse"]=c[1:]
            params[f"rate_{rate}_{model}_step"]=np.cumsum(c[1:])
            params[f"rate_{rate}_{model}_frequency_response"]=np.fft.fft(c[1:],512)[:257]
        params[f"rate_{rate}_static_gray_lut"]=lut
        for kind,num in (("pattern",3),("pattern",4),("pattern",5),
                         *(("reds",k) for k in range(1,11))):
            if (kind,num)==("pattern",5):xx,yy=x,y
            else:
                xx,yy,iq,byte,sample,freq=load_capture(rate,kind,num,timing,markers,cal)
                marker_rows+=corrected_markers(rate,kind,num,iq,byte,sample,freq)
            use=slice(120,None) if (kind,num)==("pattern",5) else slice(None)
            xx=xx[use];yy=yy[use]
            gray=lut[np.rint(xx*255).astype(np.uint8)]
            for model,p in (("awgn",xx+bias),("gray_heteroscedastic",gray),
                            ("fir",predict(xx,fitted["fir"][1])),
                            ("hammerstein",predict(gray,fitted["hammerstein"][1]))):
                rows.append(dict(rate_ksps=rate,kind=kind,number=num,model=model,
                                 selected_fir_taps=fitted["fir"][0],
                                 selected_hammerstein_taps=fitted["hammerstein"][0],
                                 n_pixels=xx.size,**score(yy,p)))
        for num in (1,2):
            _,_,iq,byte,sample,freq=load_capture(rate,"pattern",num,timing,markers,cal)
            marker_rows+=corrected_markers(rate,"pattern",num,iq,byte,sample,freq)
        print(f"{rate} kSPS corrected IQ models complete",flush=True)
    pd.DataFrame(rows).to_csv(DEST/"corrected_iq_model_validation.csv",index=False)
    new=pd.DataFrame(marker_rows)
    new.to_csv(DEST/"corrected_iq_marker_response.csv",index=False)
    old=pd.read_csv(OUT/"stage3"/"iq_marker_response.csv")
    j=new.merge(old,on=["rate_ksps","kind","number","group"],suffixes=("_stage4","_stage3"))
    j["contrast_amplitude_difference"]=j.contrast_amplitude_stage4-j.contrast_amplitude_stage3
    j["contrast_phase_difference_rad"]=np.angle(np.exp(1j*(
        j.contrast_phase_rad_stage4-j.contrast_phase_rad_stage3)))
    j[["rate_ksps","kind","number","group","contrast_amplitude_difference",
       "contrast_phase_difference_rad"]].to_csv(DEST/"stage3_stage4_marker_differences.csv",index=False)
    oldm=pd.read_csv(OUT/"stage3"/"iq_model_validation_metrics.csv")
    newm=pd.DataFrame(rows)
    m=newm.merge(oldm,on=["rate_ksps","kind","number","model"],suffixes=("_stage4","_stage3"))
    m["complex_rmse_difference"]=m.complex_rmse_stage4-m.complex_rmse_stage3
    m[["rate_ksps","kind","number","model","complex_rmse_stage3","complex_rmse_stage4",
       "complex_rmse_difference"]].to_csv(DEST/"stage3_stage4_iq_model_differences.csv",index=False)
    np.savez_compressed(DEST/"corrected_iq_channel_models.npz",**params)


if __name__=="__main__":run()
