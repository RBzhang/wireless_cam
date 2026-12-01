"""Scene bootstrap for equivalent REDS BMP FIR response parameters.

The tap length is fixed by the separate validation split; training scenes are
resampled to quantify uncertainty of the fitted *equivalent* response.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import OUT,RATES
from reds_gop_dataset import SPLITS
from stage3_models import pair,matrix,ridge

DEST=OUT/"stage3"


def parameters(h,rate):
    e=np.cumsum(h*h)/np.sum(h*h)
    mag=abs(np.fft.rfft(h,2048));db=20*np.log10(mag/max(mag[0],1e-12)+1e-12)
    crossings=np.flatnonzero(db<=-3)
    return dict(impulse_energy_95_lag_px=int(np.searchsorted(e,.95)),
                isi_energy_fraction=float(np.sum(h[1:]**2)/np.sum(h*h)),
                first_3db_hz=float(crossings[0]/2048*rate*1000) if len(crossings) else np.nan,
                first_tap=float(h[0]))


def run(nboot=300):
    model=np.load(DEST/"identified_channel_models.npz")
    rng=np.random.default_rng(20261201)
    rows=[]
    for rate in RATES:
        lut=model[f"rate_{rate}_gray_lut"]
        for kind in ("fir","hammerstein"):
            taps=len(model[f"rate_{rate}_{kind}_coeff"])-2
            grams=[];crosses=[]
            for scene in SPLITS["train"]:
                x,y=pair(rate,scene,0)
                if kind=="hammerstein":x=lut[np.rint(x*255).astype(np.uint8)]
                v=matrix(x,taps,32);t=y[:,::32].ravel()
                a=np.column_stack((np.ones(len(t)),v))
                grams.append(a.T@a);crosses.append(a.T@t)
            G=np.stack(grams);b=np.stack(crosses)
            draw=rng.integers(0,len(G),(nboot,len(G)))
            params=[]
            for ii in draw:
                h=ridge(G[ii].sum(0),b[ii].sum(0))[1:]
                params.append(parameters(h,rate))
            d=pd.DataFrame(params)
            for metric in d.columns:
                x=d[metric].dropna().to_numpy()
                rows.append(dict(rate_ksps=rate,model=kind,metric=metric,
                                 n_training_scenes=len(G),n_bootstraps=nboot,
                                 point=parameters(model[f"rate_{rate}_{kind}_impulse"],rate)[metric],
                                 ci95_low=float(np.percentile(x,2.5)),
                                 ci95_high=float(np.percentile(x,97.5))))
            print(rate,kind,flush=True)
    pd.DataFrame(rows).to_csv(DEST/"model_parameter_scene_bootstrap.csv",index=False)


if __name__=="__main__":run()
