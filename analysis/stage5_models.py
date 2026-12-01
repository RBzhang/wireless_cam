"""Stage-4 group-continuous BMP FIR audit and GT-only edge validation.

All fits condition on known GT and describe the saved-BMP chain. Test scenes
are never used for coefficient or edge-curve selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, RATES, load_gray
from iq_spectrum import PATTERNS
from reds_gop_dataset import SPLITS
from stage3_models import pair, matrix, ridge, snake
from stage4_bmp import choose_curve

FREQ=np.arange(0,25001,1000,dtype=float)
TAUS=np.geomspace(2,80,250)


def transfer(coef,rate):
    h=np.asarray(coef[1:],float)
    delay=np.arange(len(h))/(rate*1000)
    H=np.exp(-2j*np.pi*FREQ[:,None]*delay[None,:])@h
    phase=np.unwrap(np.angle(H))
    gd=-np.gradient(phase,2*np.pi*FREQ)*1e6
    return h,H,phase,gd


def tau_fit(observed):
    # observed shape: rates x frequencies, excluding DC
    target=20*np.log10(np.maximum(observed,1e-9))
    pred=20*np.log10(1/np.sqrt(1+(2*np.pi*FREQ[1:,None]*TAUS[None,:]*1e-6)**2))
    mse=np.mean((target[:,:,None]-pred[None,:,:])**2,axis=(0,1))
    j=int(np.argmin(mse))
    return float(TAUS[j]),float(np.sqrt(mse[j]))


def all_transfer(coefs):
    H=[]
    for rate,c in zip(RATES,coefs):H.append(transfer(c,rate)[1])
    return np.asarray(H)


def gram_per_scene(rate,scenes,taps):
    gram=[];cross=[]
    for scene in scenes:
        x,y=pair(rate,scene,0)
        v=matrix(x.reshape(12,6400),taps,32)
        a=np.column_stack((np.ones(len(v)),v))
        target=y.reshape(12,6400)[:,::32].ravel()
        gram.append(a.T@a);cross.append(a.T@target)
    return np.asarray(gram),np.asarray(cross)


def bootstrap(coef0,scenes,rep=250):
    rng=np.random.default_rng(551)
    cache={}
    for rate in RATES:
        taps=len(coef0[rate])-2
        cache[rate]=gram_per_scene(rate,scenes,taps)
        print(f"{rate} kSPS: {len(scenes)} training scene sufficient statistics",flush=True)
    rows=[]
    for boot in range(rep):
        ix=rng.integers(0,len(scenes),len(scenes))
        coefs=[]
        for rate in RATES:
            grams,crosses=cache[rate]
            c=ridge(grams[ix].sum(0),crosses[ix].sum(0))
            coefs.append(c)
            H=transfer(c,rate)[1]
            tau,rmse=tau_fit((abs(H[None,1:])/abs(H[0])) )
            rows.append(dict(bootstrap=boot,scope="per_rate",rate_ksps=rate,
                tau_us=tau,fit_rmse_db=rmse,dc_gain=float(c[1:].sum()),
                intercept=float(c[0])))
        H=all_transfer(coefs)
        tau,rmse=tau_fit(abs(H[:,1:])/abs(H[:,0:1]))
        rows.append(dict(bootstrap=boot,scope="shared",rate_ksps=np.nan,
            tau_us=tau,fit_rmse_db=rmse,dc_gain=np.nan,intercept=np.nan))
    return pd.DataFrame(rows)


def edge_events_gt_only(x,y,max_events=160):
    """Stage-4 geometric GT conditions, retaining all RX contrasts."""
    g=np.rint(x*255).astype(np.float64);r=y*255
    for row in range(240):
        d=np.diff(g[row]);cand=np.flatnonzero(abs(d)>=64)+1
        cand=cand[(cand>=17)&(cand<=303)]
        if len(cand)>max_events:
            cand=cand[np.linspace(0,len(cand)-1,max_events).astype(int)]
        for col in cand:
            pre=g[row,col-8:col];post=g[row,col:col+8]
            if pre.std()>14 or post.std()>14:continue
            a=float(pre.mean());b=float(post.mean());span=b-a
            if abs(span)<64:continue
            pre_ok=abs(g[row,col-16:col][::-1]-a)<=20
            post_ok=abs(g[row,col:col+16]-b)<=20
            bad=np.flatnonzero(~pre_ok);prelen=int(bad[0]) if len(bad) else 16
            bad=np.flatnonzero(~post_ok);postlen=int(bad[0]) if len(bad) else 16
            plateau=min(prelen,postlen)
            if plateau<8:continue
            pairkey=f"{int(min(a,b)//64)}_{int(min(3,max(a,b)//64))}"
            stratum=(f"{pairkey}_span{'128+' if abs(span)>=128 else '64-127'}_"
                     f"plateau{'12+' if plateau>=12 else '8-11'}")
            rp=float(r[row,col-8:col].mean());rq=float(r[row,col+4:col+8].mean())
            yield pairkey,stratum,"rise" if span>0 else "fall",a,b,rp,rq,r[row,col:col+8]


def edge_validation(coef0,smoke=False):
    training=pd.read_csv(OUT/"stage4"/"edge_response_train_curves.csv")
    models=np.load(OUT/"stage3"/"identified_channel_models.npz")
    curves={};counts={}
    for (rate,key,direction),g in training.groupby(["rate_ksps","endpoint_pair","direction"]):
        curves[(rate,key,direction)]=g.sort_values("offset_pixels").normalized_rx_response.to_numpy(float)
        counts[(rate,key,direction)]=int(g.n_train_edges.iloc[0])
    records=[]
    for rate in RATES:
        lut=models[f"rate_{rate}_gray_lut"]
        cv={(k,d):v for (r,k,d),v in curves.items() if r==rate}
        ct={(k,d):v for (r,k,d),v in counts.items() if r==rate}
        scenes=SPLITS["test"][:2] if smoke else SPLITS["test"]
        units=[]
        for scene in scenes:
            for frame in (1,51):
                x,y=pair(rate,scene,frame)
                units.append(("test",scene,frame,x,y))
        for num in (3,4):
            stem=DATA/"IQ_test"/f"{rate}K_test_IQ"/f"received_analog_v2_{num:04d}"
            x=snake(load_gray(DATA/"test_patterns_320x240"/PATTERNS[num-1]))/255
            y=snake(load_gray(stem.with_suffix(".bmp")))/255
            units.append(("pattern",f"pattern_{num}",0,x,y))
        for split,unit,frame,x,y in units:
            agg=defaultdict(lambda:[0,0.])
            for key,stratum,direction,a,b,rp,rq,target in edge_events_gt_only(x,y):
                p0=float(np.interp(a,np.arange(256),lut*255))
                p1=float(np.interp(b,np.arange(256),lut*255))
                contrast="rx_contrast_ge20" if abs(rq-rp)>=20 else "rx_contrast_lt20"
                for model in ("symmetric","directional"):
                    curve,_=choose_curve(cv,ct,key,stratum,direction,model=="symmetric")
                    pred=p0+(p1-p0)*curve
                    for group in ("all_gt_edges",contrast):
                        record=agg[(direction,group,model)]
                        record[0]+=1;record[1]+=float(np.mean((target-pred)**2))
            for (direction,group,model),(n,total) in agg.items():
                records.append(dict(rate_ksps=rate,split=split,unit=unit,
                    frame=frame,direction=direction,edge_group=group,model=model,
                    n_gt_edges=n,mean_edge_mse_gray=total/n))
        print(f"{rate} kSPS: GT-only test edges complete",flush=True)
    return pd.DataFrame(records)


def edge_bootstrap(frame):
    rng=np.random.default_rng(552)
    test=frame[(frame.split=="test")&(frame.edge_group=="all_gt_edges")]
    scene=test.groupby(["rate_ksps","unit","direction","model"]).apply(
        lambda g: np.average(g.mean_edge_mse_gray,weights=g.n_gt_edges),
        include_groups=False).rename("mse").reset_index()
    pv=scene.pivot(index=["rate_ksps","unit","direction"],columns="model",values="mse")
    pv["difference"]=pv.directional-pv.symmetric
    out=[]
    for (rate,direction),g in pv.groupby(level=[0,2]):
        v=g.difference.dropna().to_numpy(float)
        boot=np.mean(v[rng.integers(0,len(v),(2000,len(v)))],axis=1)
        out.append(dict(rate_ksps=rate,direction=direction,n_scenes=len(v),
            mean_directional_minus_symmetric_mse=float(v.mean()),
            ci95_lo=float(np.percentile(boot,2.5)),ci95_hi=float(np.percentile(boot,97.5))))
    return pd.DataFrame(out)


def run(smoke=False):
    dest=OUT/("stage5_smoke" if smoke else "stage5");dest.mkdir(exist_ok=True)
    z=np.load(OUT/"stage4"/"group_continuous_fir_models.npz")
    coef0={rate:z[f"rate_{rate}_group_continuous_coeff"] for rate in RATES}
    rows=[];steps=[]
    for rate,c in coef0.items():
        h,H,phase,gd=transfer(c,rate)
        for j,(hv,sv) in enumerate(zip(h,np.cumsum(h))):
            steps.append(dict(rate_ksps=rate,lag_pixel=j,time_us=j*1000/rate,
                impulse_coefficient=hv,absolute_step=sv,normalized_step=sv/h.sum()))
        for f,hh,ph,gdelay in zip(FREQ,H,phase,gd):
            rows.append(dict(rate_ksps=rate,frequency_hz=f,
                absolute_gain=abs(hh),normalized_gain=abs(hh)/abs(h.sum()),
                gain_db=20*np.log10(max(abs(hh)/abs(h.sum()),1e-12)),
                phase_rad=ph,group_delay_us=gdelay,dc_gain=float(h.sum()),
                intercept=float(c[0])))
    pd.DataFrame(rows).to_csv(dest/"group_fir_complex_frequency_response.csv",index=False)
    pd.DataFrame(steps).to_csv(dest/"group_fir_step_response.csv",index=False)
    H=all_transfer(list(coef0.values()))
    fit=[]
    for rate,h in zip(RATES,H):
        tau,rmse=tau_fit(abs(h[None,1:])/abs(h[0]))
        fit.append(dict(scope="per_rate",rate_ksps=rate,tau_us=tau,fit_rmse_db=rmse))
    tau,rmse=tau_fit(abs(H[:,1:])/abs(H[:,0:1]))
    fit.append(dict(scope="shared",rate_ksps=np.nan,tau_us=tau,fit_rmse_db=rmse))
    for j,rate in enumerate(RATES):
        sub=np.delete(H,j,axis=0)
        t,_=tau_fit(abs(sub[:,1:])/abs(sub[:,0:1]))
        pred=20*np.log10(1/np.sqrt(1+(2*np.pi*FREQ[1:]*t*1e-6)**2))
        target=20*np.log10(abs(H[j,1:])/abs(H[j,0]))
        fit.append(dict(scope="leave_one_rate_out",rate_ksps=rate,tau_us=t,
            fit_rmse_db=float(np.sqrt(np.mean((pred-target)**2)))))
    pd.DataFrame(fit).to_csv(dest/"group_fir_first_order_fits.csv",index=False)
    scenes=SPLITS["train"][:15] if smoke else SPLITS["train"]
    boots=bootstrap(coef0,scenes,rep=20 if smoke else 250)
    boots.to_csv(dest/"group_fir_scene_bootstrap.csv",index=False)
    ev=edge_validation(coef0,smoke)
    ev.to_csv(dest/"gt_only_edge_validation.csv",index=False)
    edge_bootstrap(ev).to_csv(dest/"gt_only_edge_scene_bootstrap.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
