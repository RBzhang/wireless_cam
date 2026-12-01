"""GT-conditioned equivalent raw-IQ pixel model; independent capture validation.

Fits random-pattern IQ on its first 120 rows, selects memory on held-out rows,
then tests other independently captured patterns and ten selected REDS windows.
Per-capture known nine-level calibration endpoints normalize complex gain and
phase; this is an identification condition, never a new receiver result.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from iq_spectrum import SELECTED,PATTERNS,FS
from stage3_iq import byte_indices,pixel_complex
from stage3_models import snake,matrix,ridge,predict,TAPS

DEST=OUT/"stage3"


def load_capture(rate,kind,num,metrics,cal):
    folder=(DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ" if kind=="reds" else
            DATA/"IQ_test"/f"{rate}K_test_IQ")
    stem=folder/f"received_analog_v2_{num:04d}"
    meta=json.loads(stem.with_suffix(".json").read_text())
    row=metrics.loc[(rate,kind,num)]
    g=(load_gray(DATA/"GT_320x240"/SELECTED[num-1]) if kind=="reds" else
       load_gray(DATA/"test_patterns_320x240"/PATTERNS[num-1]))
    x=snake(g)/255
    byte,_=byte_indices(rate)
    iq=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
    hdr=int(meta["iq_capture"]["estimated_header_offset_in_file"]+row.header_lag_samples)
    y=pixel_complex(iq,byte,hdr,row.effective_samples_per_byte,row.refined_if_hz)
    a=cal.loc[(rate,kind,num,0)];b=cal.loc[(rate,kind,num,255)]
    z0=complex(a.complex_real,a.complex_imag);z1=complex(b.complex_real,b.complex_imag)
    if abs(z1-z0)<1e-8:raise ValueError((rate,kind,num,"weak calibration contrast"))
    return x,(y-z0)/(z1-z0)


def train(x,y,lut=None):
    xx=lut[np.rint(x*255).astype(np.uint8)] if lut is not None else x
    v=matrix(xx[:120],64,8);t=y[:120,::8].ravel()
    a=np.column_stack((np.ones(len(t)),v))
    return a.conj().T@a,a.conj().T@t


def cal_lut(x,y):
    g=np.rint(x[:120].ravel()*255).astype(np.int16);z=y[:120].ravel()
    n=np.bincount(g,minlength=256)
    re=np.bincount(g,weights=z.real,minlength=256)
    im=np.bincount(g,weights=z.imag,minlength=256)
    raw=(re+1j*im)/np.maximum(n,1)
    shrink=100/(n+100)
    return (1-shrink)*raw+shrink*np.arange(256)/255


def score(y,p):
    e=y-p
    mask=(abs(y)>.1)&(abs(p)>.1)
    phase=np.angle(y[mask]*np.conj(p[mask]))
    return dict(complex_rmse=float(np.sqrt(np.mean(abs(e)**2))),
                amplitude_rmse=float(np.sqrt(np.mean((abs(y)-abs(p))**2))),
                phase_rmse_rad=float(np.sqrt(np.mean(phase**2))) if len(phase) else np.nan,
                residual_real_lag1=float(np.corrcoef(e[:,:-1].real.ravel(),e[:,1:].real.ravel())[0,1]),
                residual_imag_lag1=float(np.corrcoef(e[:,:-1].imag.ravel(),e[:,1:].imag.ravel())[0,1]))


def run(smoke=False):
    dest=OUT/("stage3_smoke" if smoke else "stage3");dest.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(OUT/"stage3"/"iq_amplitude_phase_metrics.csv").set_index(["rate_ksps","kind","number"])
    cal=pd.read_csv(OUT/"stage3"/"iq_gray_response.csv").set_index(["rate_ksps","kind","number","gray"])
    rows=[];params={}
    for rate in RATES:
        x,y=load_capture(rate,"pattern",5,metrics,cal)
        bias=np.mean(y[:120]-x[:120]);lut=cal_lut(x,y)
        fitted={}
        for kind,z in (("fir",None),("hammerstein",lut)):
            G,b=train(x,y,z);options=[]
            for taps in TAPS:
                c=ridge(G[:taps+2,:taps+2],b[:taps+2])
                xx=lut[np.rint(x[120:]*255).astype(np.uint8)] if z is not None else x[120:]
                pred=predict(xx,c)
                options.append((np.mean(abs(y[120:]-pred)**2),taps,c))
            _,taps,c=min(options,key=lambda v:v[0]);fitted[kind]=(taps,c)
            params[f"rate_{rate}_{kind}_coeff"]=c
            params[f"rate_{rate}_{kind}_impulse"]=c[1:]
            params[f"rate_{rate}_{kind}_step"]=np.cumsum(c[1:])
            params[f"rate_{rate}_{kind}_frequency_response"]=np.fft.rfft(c[1:],512) if np.isrealobj(c) else np.fft.fft(c[1:],512)
            params[f"rate_{rate}_{kind}_isi_energy_fraction"]=np.asarray(
                np.sum(abs(c[2:])**2)/max(np.sum(abs(c[1:])**2),1e-30))
        params[f"rate_{rate}_static_gray_lut"]=lut
        params[f"rate_{rate}_awgn_bias"]=np.asarray(bias)
        for kind,num in (("pattern",3),("pattern",4),("pattern",5),
                         *(("reds",i) for i in range(1,3 if smoke else 11))):
            xx,yy=(x,y) if (kind,num)==("pattern",5) else load_capture(rate,kind,num,metrics,cal)
            use=(slice(120,None) if (kind,num)==("pattern",5) else slice(None))
            xx=xx[use];yy=yy[use]
            p_gray=lut[np.rint(xx*255).astype(np.uint8)]
            for model,p in (("awgn",xx+bias),("gray_heteroscedastic",p_gray),
                            ("fir",predict(xx,fitted["fir"][1])),
                            ("hammerstein",predict(p_gray,fitted["hammerstein"][1]))):
                rows.append(dict(rate_ksps=rate,kind=kind,number=num,model=model,
                                 validation_unit="independent_capture" if num!=5 or kind!="pattern" else "heldout_rows_same_capture",
                                 n_pixels=xx.size,**score(yy,p)))
        print(f"{rate} kSPS IQ FIR {fitted['fir'][0]} taps, Hammerstein {fitted['hammerstein'][0]} taps",flush=True)
    pd.DataFrame(rows).to_csv(dest/"iq_model_validation_metrics.csv",index=False)
    np.savez_compressed(dest/"identified_iq_channel_models.npz",**params)
    print(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
