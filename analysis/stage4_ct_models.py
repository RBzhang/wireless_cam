"""Compare Stage-3 saved-BMP FIRs on one physical-time frequency axis.

The fitted response is an equivalent BMP chain, including its fixed decoder.
It is not an RF-only transfer function or a measurement of the 35 kHz block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import OUT,RATES

DEST=OUT/"stage4"
FREQ=np.arange(1000,25001,1000,dtype=float)


def response(model,params,f):
    if model=="first_order":
        return abs(1/(1+2j*np.pi*f*params[0]))
    if model=="second_order":
        return abs(1/((1+2j*np.pi*f*params[0])*(1+2j*np.pi*f*params[1])))
    if model=="two_time_constants":
        t1,t2,a=params
        return abs(a/(1+2j*np.pi*f*t1)+(1-a)/(1+2j*np.pi*f*t2))
    raise ValueError(model)


def fit_grid(model,frequencies,observed):
    if model=="first_order":
        options=((t,) for t in np.geomspace(2e-6,80e-6,200))
    elif model=="second_order":
        grid=np.geomspace(2e-6,60e-6,44)
        options=((a,b) for i,a in enumerate(grid) for b in grid[i:])
    else:
        grid=np.geomspace(2e-6,100e-6,32)
        options=((a,b,c) for i,a in enumerate(grid) for b in grid[i+1:]
                 for c in np.linspace(.1,.9,9))
    best=(np.inf,None)
    target=20*np.log10(np.maximum(observed,1e-6))
    for p in options:
        pred=20*np.log10(np.maximum(response(model,p,frequencies),1e-6))
        mse=float(np.mean((pred-target)**2))
        if mse<best[0]:best=(mse,p)
    return best


def run():
    DEST.mkdir(exist_ok=True)
    z=np.load(OUT/"stage3"/"identified_channel_models.npz")
    curves=[];fitrows=[];predictions=[]
    for rate in RATES:
        h=z[f"rate_{rate}_fir_impulse"].astype(float)
        t=np.arange(len(h))*1e6/(rate*1000)
        step=np.cumsum(h)/h.sum()
        for k,(tv,hv,sv) in enumerate(zip(t,h,step)):
            curves.append(dict(rate_ksps=rate,lag_pixel=k,time_us=tv,
                               impulse_coefficient=hv,normalized_step=sv))
        H=np.asarray([np.sum(h*np.exp(-2j*np.pi*f*np.arange(len(h))/(rate*1000)))
                      for f in FREQ])
        mag=abs(H)/abs(h.sum())
        for f,m in zip(FREQ,mag):
            predictions.append(dict(rate_ksps=rate,frequency_hz=f,
                   model="free_fir",gain_db=20*np.log10(max(m,1e-12)),
                   fitting_role="observed_equivalent_bmp"))
    obs=pd.DataFrame(predictions)
    for model in ("first_order","second_order","two_time_constants"):
        data=obs[obs.model=="free_fir"]
        f=data.frequency_hz.to_numpy();y=10**(data.gain_db.to_numpy()/20)
        loss,p=fit_grid(model,f,y)
        fitrows.append(dict(model=model,scope="shared_all_five",rate_ksps=np.nan,
                            fit_rmse_db=np.sqrt(loss),tau1_us=p[0]*1e6,
                            tau2_us=p[1]*1e6 if len(p)>1 else np.nan,
                            mixture_weight=p[2] if len(p)>2 else np.nan))
        for rate in RATES:
            for freq,gain in zip(FREQ,response(model,p,FREQ)):
                predictions.append(dict(rate_ksps=rate,frequency_hz=freq,
                                        model=model,gain_db=20*np.log10(gain),
                                        fitting_role="shared_fit"))
        for rate in RATES:
            g=data[data.rate_ksps==rate]
            y=10**(g.gain_db.to_numpy()/20)
            local,p_local=fit_grid(model,FREQ,y)
            fitrows.append(dict(model=model,scope="per_rate",rate_ksps=rate,
                                fit_rmse_db=np.sqrt(local),tau1_us=p_local[0]*1e6,
                                tau2_us=p_local[1]*1e6 if len(p_local)>1 else np.nan,
                                mixture_weight=p_local[2] if len(p_local)>2 else np.nan))
            train=data[data.rate_ksps!=rate]
            val=fit_grid(model,train.frequency_hz.to_numpy(),
                         10**(train.gain_db.to_numpy()/20))[1]
            hold=np.sqrt(np.mean((20*np.log10(np.maximum(response(model,val,FREQ),1e-6))-
                                   g.gain_db.to_numpy())**2))
            fitrows.append(dict(model=model,scope="leave_one_rate_out",rate_ksps=rate,
                                fit_rmse_db=hold,tau1_us=val[0]*1e6,
                                tau2_us=val[1]*1e6 if len(val)>1 else np.nan,
                                mixture_weight=val[2] if len(val)>2 else np.nan))
    pd.DataFrame(curves).to_csv(DEST/"bmp_fir_physical_time.csv",index=False)
    pd.DataFrame(fitrows).to_csv(DEST/"continuous_model_fits.csv",index=False)
    pd.DataFrame(predictions).to_csv(DEST/"continuous_frequency_response.csv",index=False)


if __name__=="__main__":run()
