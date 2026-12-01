"""Random-gray identified saved-BMP FIR/Hammerstein models, capture validation."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from iq_spectrum import SELECTED,PATTERNS
from stage3_models import snake,matrix,ridge,predict,TAPS,score


def pair(rate,kind,num):
    if kind=="pattern":
        gt=DATA/"test_patterns_320x240"/PATTERNS[num-1]
        rx=DATA/"IQ_test"/f"{rate}K_test_IQ"/f"received_analog_v2_{num:04d}.bmp"
    else:
        gt=DATA/"GT_320x240"/SELECTED[num-1]
        rx=DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ"/f"received_analog_v2_{num:04d}.bmp"
    return snake(load_gray(gt))/255,snake(load_gray(rx))/255


def train(x,y,lut=None):
    xx=lut[np.rint(x*255).astype(np.uint8)] if lut is not None else x
    v=matrix(xx[:120],64,8);t=y[:120,::8].ravel()
    a=np.column_stack((np.ones(len(t)),v))
    return a.T@a,a.T@t


def lut_fit(x,y):
    g=np.rint(x[:120].ravel()*255).astype(np.int16);v=y[:120].ravel()
    n=np.bincount(g,minlength=256)
    raw=np.bincount(g,weights=v,minlength=256)/np.maximum(n,1)
    shrink=100/(n+100)
    return (1-shrink)*raw+shrink*np.arange(256)/255


def run(smoke=False):
    dest=OUT/("stage3_smoke" if smoke else "stage3");dest.mkdir(exist_ok=True)
    rows=[];params={}
    for rate in RATES:
        x,y=pair(rate,"pattern",5);bias=float(np.mean(y[:120]-x[:120]));lut=lut_fit(x,y)
        selected={}
        for kind,nonlin in (("fir",None),("hammerstein",lut)):
            gram,cross=train(x,y,nonlin);choices=[]
            for taps in TAPS:
                c=ridge(gram[:taps+2,:taps+2],cross[:taps+2])
                xx=lut[np.rint(x[120:]*255).astype(np.uint8)] if nonlin is not None else x[120:]
                choices.append((np.mean((y[120:]-predict(xx,c))**2),taps,c))
            _,taps,c=min(choices,key=lambda z:z[0]);selected[kind]=(taps,c)
            params[f"rate_{rate}_{kind}_coeff"]=c
            params[f"rate_{rate}_{kind}_impulse"]=c[1:]
            params[f"rate_{rate}_{kind}_step"]=np.cumsum(c[1:])
            params[f"rate_{rate}_{kind}_frequency_response"]=np.fft.rfft(c[1:],512)
            params[f"rate_{rate}_{kind}_isi_energy_fraction"]=np.asarray(
                np.sum(c[2:]**2)/max(np.sum(c[1:]**2),1e-30))
        params[f"rate_{rate}_static_gray_lut"]=lut
        for kind,num in (("pattern",3),("pattern",4),("pattern",5),
                         *(("reds",i) for i in range(1,3 if smoke else 11))):
            xx,yy=(x,y) if (kind,num)==("pattern",5) else pair(rate,kind,num)
            unit="heldout_rows_same_capture" if (kind,num)==("pattern",5) else "independent_capture"
            if (kind,num)==("pattern",5):xx=xx[120:];yy=yy[120:]
            z=lut[np.rint(xx*255).astype(np.uint8)]
            for model,p in (("awgn",xx+bias),("gray_heteroscedastic",z),
                            ("fir",predict(xx,selected["fir"][1])),
                            ("hammerstein",predict(z,selected["hammerstein"][1]))):
                rows.append(dict(rate_ksps=rate,kind=kind,number=num,model=model,
                                 validation_unit=unit,n_pixels=xx.size,**score(yy,p)))
        print(f"{rate} kSPS pattern BMP FIR {selected['fir'][0]} taps, Hammerstein {selected['hammerstein'][0]} taps",flush=True)
    pd.DataFrame(rows).to_csv(dest/"pattern_bmp_model_validation.csv",index=False)
    np.savez_compressed(dest/"identified_pattern_bmp_models.npz",**params)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
