"""Scene-disjoint marginal tests of constant vs gray-dependent Gaussian noise."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import OUT,RATES
from reds_gop_dataset import SPLITS
from stage3_models import pair

DEST=OUT/"stage3"


def run():
    z=np.load(DEST/"identified_channel_models.npz")
    rows=[]
    for rate in RATES:
        bias=float(z[f"rate_{rate}_awgn_bias_gray"])/255
        sigma=float(z[f"rate_{rate}_awgn_sigma_gray"])/255
        lut=z[f"rate_{rate}_gray_lut"]
        var=z[f"rate_{rate}_gray_var"]
        for split,scenes in (("validation",SPLITS["val"]),("test",SPLITS["test"])):
            for scene in scenes:
                for frame in (1,51):
                    x,y=pair(rate,scene,frame)
                    g=np.rint(x*255).astype(np.uint8)
                    for name,mean,v in (("awgn",x+bias,np.full_like(x,sigma*sigma)),
                                        ("gray_heteroscedastic",lut[g],var[g])):
                        e=y-mean;sd=np.sqrt(v)
                        nll=.5*(np.log(2*np.pi*v)+e*e/v)
                        rows.append(dict(rate_ksps=rate,split=split,scene=scene,frame=frame,
                                         model=name,gaussian_nll_nats_per_pixel=float(np.mean(nll)),
                                         standardized_residual_variance=float(np.mean((e/sd)**2)),
                                         empirical_95_coverage=float(np.mean(abs(e)<=1.96*sd)),
                                         empirical_3sigma_tail=float(np.mean(abs(e)>3*sd))))
        print(rate,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(DEST/"noise_model_validation_by_frame.csv",index=False)
    rng=np.random.default_rng(20261201);summary=[]
    for keys,g in frame.groupby(["rate_ksps","split","model"]):
        a=g.groupby("scene").mean(numeric_only=True)
        for metric in ("gaussian_nll_nats_per_pixel","standardized_residual_variance",
                       "empirical_95_coverage","empirical_3sigma_tail"):
            v=a[metric].to_numpy();ii=rng.integers(0,len(v),(2000,len(v)));b=v[ii].mean(1)
            summary.append(dict(rate_ksps=keys[0],split=keys[1],model=keys[2],
                                metric=metric,n_scenes=len(v),mean=float(v.mean()),
                                ci95_low=float(np.percentile(b,2.5)),
                                ci95_high=float(np.percentile(b,97.5))))
    pd.DataFrame(summary).to_csv(DEST/"noise_model_validation_metrics.csv",index=False)


if __name__=="__main__":run()
