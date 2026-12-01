"""Sensitivity of Stage-4 unfiltered 5-MSPS Barker step curves to estimators.

The input is one event-averaged curve per independent IQ capture and direction.
No saved BMP or receiver setting is changed. Re-normalized plateaus operate
on the saved capture average, so they are sensitivity checks, not new events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import OUT

DEST=OUT/"stage5"


def crossing(t,y,level,held=0):
    good=(y>=level).astype(np.int32)
    if held>1:
        good=np.convolve(good,np.ones(held,dtype=np.int32),mode="valid")==held
        tt=t[:len(good)]
    else:tt=t
    j=np.flatnonzero(good)
    return float(tt[j[0]]) if len(j) else np.nan


def isotonic(y):
    """Unweighted nondecreasing PAVA; transparent monotone diagnostic."""
    values=[];weights=[];starts=[]
    for i,value in enumerate(y):
        values.append(float(value));weights.append(1);starts.append(i)
        while len(values)>1 and values[-2]>values[-1]:
            n=weights[-2]+weights[-1]
            v=(values[-2]*weights[-2]+values[-1]*weights[-1])/n
            values[-2:]=[v];weights[-2:]=[n];starts.pop()
    return np.repeat(values,weights)


def fit_first_order(t,y):
    """Causal exponential with freely fitted onset and direction-specific tau."""
    keep=(t>=-70)&(t<=115)
    tt=t[keep][::5];yy=y[keep][::5]
    best=(np.inf,np.nan,np.nan)
    for onset in np.arange(-45,31,2):
        dt=np.maximum(tt-onset,0)
        for tau in np.arange(6,121,2):
            pred=-np.expm1(-dt/tau)
            loss=float(np.mean((yy-pred)**2))
            if loss<best[0]:best=(loss,onset,tau)
    loss,onset,tau=best
    return float(onset-tau*np.log(.9)),float(onset-tau*np.log(.1)),float(np.sqrt(loss)),float(tau)


def estimate(t,y,method,window=(-80,120),anchor=0):
    mask=(t+anchor>=window[0])&(t+anchor<=window[1])
    tt=t[mask]+anchor;yy=y[mask]
    if method=="first_crossing":
        t10=crossing(tt,yy,.1);t90=crossing(tt,yy,.9)
        return t10,t90,np.nan,np.nan
    if method=="first_crossing_guard45":
        guard=tt>=-45
        t10=crossing(tt[guard],yy[guard],.1)
        t90=crossing(tt[guard],yy[guard],.9)
        return t10,t90,np.nan,np.nan
    if method=="sustained_5us":
        t10=crossing(tt,yy,.1,25);t90=crossing(tt,yy,.9,25)
        return t10,t90,np.nan,np.nan
    if method=="monotone_pava":
        fit=isotonic(yy)
        t10=crossing(tt,fit,.1);t90=crossing(tt,fit,.9)
        return t10,t90,float(np.sqrt(np.mean((fit-yy)**2))),np.nan
    if method=="causal_exponential":
        return fit_first_order(tt,yy)
    raise ValueError(method)


def renormalize(t,y,variant):
    if variant=="stage4":return y.copy()
    if variant=="outer":pre=(-135,-105);post=(105,135)
    elif variant=="inner":pre=(-105,-75);post=(75,105)
    else:raise ValueError(variant)
    a=float(y[(t>=pre[0])&(t<=pre[1])].mean())
    b=float(y[(t>=post[0])&(t<=post[1])].mean())
    if abs(b-a)<.1:return np.full_like(y,np.nan)
    return (y-a)/(b-a)


def rows_for_curves(frame):
    rows=[]
    for (rate,kind,num,direction),g in frame.groupby(
        ["rate_ksps","kind","number","direction"],sort=False):
        g=g.sort_values("time_us")
        t=g.time_us.to_numpy(float);raw=g.normalized_response.to_numpy(float)
        for variant in ("stage4","outer","inner"):
            y=renormalize(t,raw,variant)
            for window in ((-80,120),(-80,100)):
                for anchor in (0,-5,5):
                    if variant!="stage4" and (window!=(-80,120) or anchor):continue
                    if variant=="stage4" and window!=(-80,120) and anchor:continue
                    for method in ("first_crossing","first_crossing_guard45","sustained_5us",
                                   "monotone_pava","causal_exponential"):
                        if method=="causal_exponential" and (
                            variant!="stage4" or window!=(-80,120) or anchor):
                            continue
                        t10,t90,fit_rmse,tau=estimate(t,y,method,window,anchor)
                        rows.append(dict(rate_ksps=rate,kind=kind,number=num,
                            direction=direction,method=method,plateau_variant=variant,
                            window_end_us=window[1],anchor_shift_us=anchor,
                            t10_us=t10,t90_us=t90,
                            rise_10_90_us=t90-t10 if np.isfinite(t10+t90) else np.nan,
                            fit_rmse=fit_rmse,fitted_tau_us=tau))
    return pd.DataFrame(rows)


def bootstrap(frame):
    rng=np.random.default_rng(501)
    units=frame[(frame.plateau_variant=="stage4")&
                (frame.window_end_us==120)&(frame.anchor_shift_us==0)]
    out=[]
    for (rate,method),g in units.groupby(["rate_ksps","method"]):
        p=g.pivot(index=["kind","number"],columns="direction",values="rise_10_90_us")
        for label,v in (("rise",p["rise"]),("fall",p["fall"]),
                        ("fall_minus_rise",p["fall"]-p["rise"])):
            a=v.dropna().to_numpy(float)
            if not len(a):continue
            sampled=np.mean(a[rng.integers(0,len(a),(2000,len(a)))],axis=1)
            out.append(dict(rate_ksps=rate,method=method,statistic=label,
                n_captures=len(a),mean_us=float(a.mean()),median_us=float(np.median(a)),
                ci95_lo_us=float(np.percentile(sampled,2.5)),
                ci95_hi_us=float(np.percentile(sampled,97.5))))
    return pd.DataFrame(out)


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(OUT/"stage4"/"sample_step_curves.csv")
    frame=frame[frame.component=="complex"]
    estimates=rows_for_curves(frame)
    estimates.to_csv(DEST/"step_method_by_capture.csv",index=False)
    bootstrap(estimates).to_csv(DEST/"step_method_bootstrap.csv",index=False)


if __name__=="__main__":run()
