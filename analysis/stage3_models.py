"""Equivalent saved-BMP models with scene-disjoint train/val/test evaluation.

These GT-conditioned diagnostics identify statistical distortion. They do not
produce a receiver output or estimate performance with unknown current GT.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from reds_gop_dataset import SPLITS

DEST=OUT/"stage3"
TAPS=(4,8,16,32,64)


def snake(a):
    b=np.asarray(a,dtype=np.float64).copy();b[1::2]=b[1::2,::-1]
    return b


def pair(rate,scene,frame):
    s=f"{frame:08d}"
    g=load_gray(DATA/"GT_320x240"/scene/f"{s}.png")
    r=load_gray(DATA/"receive_REDS"/f"{rate}KSPS"/scene/f"{s}.bmp")
    return snake(g)/255,snake(r)/255


def matrix(x,taps,step=1):
    a=np.pad(x,((0,0),(taps,0)),mode="edge")
    v=np.lib.stride_tricks.sliding_window_view(a,taps+1,axis=1)[:,:,::-1]
    return v[:,::step].reshape(-1,taps+1)


def ridge(gram,cross,scale=1e-3):
    d=gram.shape[0];reg=scale*np.trace(gram)/d
    return np.linalg.solve(gram+reg*np.eye(d),cross)


def predict(x,coef):
    taps=len(coef)-2
    v=matrix(x,taps)
    return (v@coef[1:]+coef[0]).reshape(x.shape)


def fit_sufficient(scenes,rate,lut=None,smoke=False):
    p=65;gram=np.zeros((p+1,p+1));cross=np.zeros(p+1)
    for i,scene in enumerate(scenes):
        x,y=pair(rate,scene,0)
        if lut is not None:x=lut[np.rint(x*255).astype(np.uint8)]
        v=matrix(x,64,32);t=y[:,::32].ravel()
        a=np.column_stack((np.ones(len(t)),v))
        gram+=a.T@a;cross+=a.T@t
    return gram,cross


def coeff(gram,cross,taps):
    # Features are [intercept, x_t, x_t-1, ..., x_t-64].
    return ridge(gram[:taps+2,:taps+2],cross[:taps+2])


def mean_and_var(scenes,rate):
    n=np.zeros(256);sy=np.zeros(256);sy2=np.zeros(256)
    err=[]
    for scene in scenes:
        x,y=pair(rate,scene,0)
        g=np.rint(x.ravel()*255).astype(np.int16);v=y.ravel()
        n+=np.bincount(g,minlength=256)
        sy+=np.bincount(g,weights=v,minlength=256)
        sy2+=np.bincount(g,weights=v*v,minlength=256)
        err.append((v-x.ravel()))
    e=np.concatenate(err)
    bias=float(e.mean());sigma=float(e.std())
    lut=sy/np.maximum(n,1)
    var=np.maximum(sy2/np.maximum(n,1)-lut*lut,1e-8)
    # Shrink scarce levels toward an identity-plus-bias baseline.
    shrink=300/(n+300)
    lut=(1-shrink)*lut+shrink*(np.arange(256)/255+bias)
    var=(1-shrink)*var+shrink*sigma*sigma
    return bias,sigma,lut,var,n


def score(y,pred):
    r=y-pred;e=r.ravel();c=e.mean();s=e.std()
    z=(e-c)/s if s else e*0
    psd=np.mean(abs(np.fft.rfft(r,axis=1))**2,axis=0)
    ypsd=np.mean(abs(np.fft.rfft(y,axis=1))**2,axis=0)
    ppsd=np.mean(abs(np.fft.rfft(pred,axis=1))**2,axis=0)
    return dict(rmse_gray=float(np.sqrt(np.mean(e*e))*255),
                bias_gray=float(c*255),skewness=float(np.mean(z**3)),
                excess_kurtosis=float(np.mean(z**4)-3),
                residual_horizontal_lag1=float(np.corrcoef(r[:,:-1].ravel(),r[:,1:].ravel())[0,1]),
                residual_vertical_lag1=float(np.corrcoef(r[:-1].ravel(),r[1:].ravel())[0,1]),
                residual_high_frequency_fraction=float(psd[81:].sum()/max(psd.sum(),1e-30)),
                predicted_vs_rx_spectrum_l1=float(np.mean(abs(np.log10(ppsd[1:]+1e-9)-
                                                              np.log10(ypsd[1:]+1e-9)))))


def run(smoke=False):
    global DEST
    DEST=OUT/("stage3_smoke" if smoke else "stage3");DEST.mkdir(parents=True,exist_ok=True)
    results=[];scene_results=[];parameters={}
    for rate in RATES:
        train=SPLITS["train"][:12] if smoke else SPLITS["train"]
        val=SPLITS["val"][:3] if smoke else SPLITS["val"]
        test=SPLITS["test"][:3] if smoke else SPLITS["test"]
        bias,sigma,lut,var,n=mean_and_var(train,rate)
        gram,cross=fit_sufficient(train,rate)
        hgram,hcross=fit_sufficient(train,rate,lut)
        # Select taps only on validation scenes.
        selected={}
        for typ,G,b in (("fir",gram,cross),("hammerstein",hgram,hcross)):
            losses=[]
            for taps in TAPS:
                c=coeff(G,b,taps);errs=[]
                for scene in val:
                    x,y=pair(rate,scene,1)
                    xx=lut[np.rint(x*255).astype(np.uint8)] if typ=="hammerstein" else x
                    z=predict(xx,c);errs.append(float(np.mean((y-z)**2)))
                losses.append((float(np.mean(errs)),taps,c))
            _,taps,c=min(losses,key=lambda z:z[0]);selected[typ]=(taps,c)
        # Train a conditional spatial + temporal residual predictor on known
        # previous received residuals; do not call it autonomous reconstruction.
        ar_G=np.zeros((2,2));ar_b=np.zeros(2)
        tc=selected["hammerstein"][1]
        for scene in train:
            x0,y0=pair(rate,scene,0);x1,y1=pair(rate,scene,1)
            p0=predict(lut[np.rint(x0*255).astype(np.uint8)],tc)
            p1=predict(lut[np.rint(x1*255).astype(np.uint8)],tc)
            r0=y0-p0;r1=y1-p1
            a=np.stack((np.pad(r1[:,:-1],((0,0),(1,0))).ravel(),r0.ravel()),axis=1)[::32]
            b=r1.ravel()[::32]
            ar_G+=a.T@a;ar_b+=a.T@b
        ar=np.linalg.solve(ar_G+1e-6*np.eye(2),ar_b)
        parameters[f"rate_{rate}_gray_lut"]=lut
        parameters[f"rate_{rate}_gray_var"]=var
        parameters[f"rate_{rate}_gray_counts"]=n
        parameters[f"rate_{rate}_fir_coeff"]=selected["fir"][1]
        parameters[f"rate_{rate}_hammerstein_coeff"]=tc
        parameters[f"rate_{rate}_correlated_residual_coeff"]=ar
        parameters[f"rate_{rate}_awgn_bias_gray"]=np.asarray(bias*255)
        parameters[f"rate_{rate}_awgn_sigma_gray"]=np.asarray(sigma*255)
        for kind in ("fir","hammerstein"):
            h=selected[kind][1][1:]
            parameters[f"rate_{rate}_{kind}_impulse"]=h
            parameters[f"rate_{rate}_{kind}_step"]=np.cumsum(h)
            parameters[f"rate_{rate}_{kind}_frequency_response"]=np.fft.rfft(h,512)
            parameters[f"rate_{rate}_{kind}_isi_energy_fraction"]=np.asarray(
                np.sum(h[1:]**2)/max(np.sum(h*h),1e-30))
        for split,scenes in (("validation",val),("test",test)):
            for scene in scenes:
                for frame in (1,51):
                    x,y=pair(rate,scene,frame);xp,yp=pair(rate,scene,frame-1)
                    p_awgn=x+bias;p_gray=lut[np.rint(x*255).astype(np.uint8)]
                    p_fir=predict(x,selected["fir"][1]);p_ham=predict(p_gray,tc)
                    pp=predict(lut[np.rint(xp*255).astype(np.uint8)],tc)
                    rp=yp-pp;rnow=y-p_ham
                    p_ar=p_ham+ar[0]*np.pad(rnow[:,:-1],((0,0),(1,0)))+ar[1]*rp
                    for name,p in (("awgn",p_awgn),("gray_heteroscedastic",p_gray),
                                   ("fir",p_fir),("hammerstein",p_ham),
                                   ("correlated_residual_conditional",p_ar)):
                        row=dict(rate_ksps=rate,split=split,scene=scene,frame=frame,
                                 model=name,selected_fir_taps=selected["fir"][0],
                                 selected_hammerstein_taps=selected["hammerstein"][0],
                                 **score(y,p))
                        scene_results.append(row)
        print(f"{rate} kSPS: FIR {selected['fir'][0]} taps, Hammerstein {selected['hammerstein'][0]} taps",flush=True)
    pd.DataFrame(scene_results).to_csv(DEST/"model_validation_by_frame.csv",index=False)
    d=pd.DataFrame(scene_results)
    rng=np.random.default_rng(20261201)
    for keys,g in d.groupby(["rate_ksps","split","model"]):
        sm=g.groupby("scene").mean(numeric_only=True)
        for metric in ("rmse_gray","bias_gray","skewness","excess_kurtosis",
                       "residual_horizontal_lag1","residual_vertical_lag1",
                       "residual_high_frequency_fraction","predicted_vs_rx_spectrum_l1"):
            a=sm[metric].dropna().to_numpy();draw=rng.integers(0,len(a),(2000,len(a)))
            m=a[draw].mean(1)
            results.append(dict(rate_ksps=keys[0],split=keys[1],model=keys[2],
                                metric=metric,scene_count=len(a),mean=float(a.mean()),
                                ci95_low=float(np.percentile(m,2.5)),
                                ci95_high=float(np.percentile(m,97.5))))
    pd.DataFrame(results).to_csv(DEST/"model_validation_metrics.csv",index=False)
    np.savez_compressed(DEST/"identified_channel_models.npz",**parameters)
    print(DEST)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
