"""Scene-level uncertainty units and source-controlled 1–64-pixel lag curves.

Reads all saved image pairs without changing prior Stage-1/2 or Stage-3 files.
Writes new Stage-3 tables only; one original REDS video is one bootstrap unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from stage3_image import hist_stats,ERROR,NPIX

DEST=OUT/"stage3"


def pair(rate,scene,frame):
    name=f"{frame:08d}"
    g=load_gray(DATA/"GT_320x240"/scene/f"{name}.png").astype(np.int16)
    r=load_gray(DATA/"receive_REDS"/f"{rate}KSPS"/scene/f"{name}.bmp").astype(np.int16)
    return g,r


def pearson(a,b):
    a=a-a.mean();b=b-b.mean();d=np.sqrt(np.dot(a,a)*np.dot(b,b))
    return float(np.dot(a,b)/d) if d else np.nan


def run():
    pixels=[];groups=[];lags=[]
    for rate in RATES:
        for si in range(270):
            scene=f"{si:03d}";hist=np.zeros(511,dtype=np.int64)
            group_mse=np.zeros(12);odd_mse=even_mse=odd_bias=even_bias=0.0
            zero=full=0
            # Per-lag sums are pooled only inside this scene; source input
            # autocorrelation is retained beside input-to-error correlation.
            lag_sums=np.zeros((64,10),dtype=np.float64)
            for frame in range(100):
                g,r=pair(rate,scene,frame);e=r-g
                hist+=np.bincount((e.ravel()+255).astype(np.int32),minlength=511)
                group_mse+=np.mean(e.reshape(12,6400).astype(float)**2,axis=1)
                odd_mse+=np.mean(e[1::2].astype(float)**2)
                even_mse+=np.mean(e[::2].astype(float)**2)
                odd_bias+=e[1::2].mean();even_bias+=e[::2].mean()
                zero+=np.count_nonzero(r==0);full+=np.count_nonzero(r==255)
                if frame%25==0:
                    g[1::2]=g[1::2,::-1];r[1::2]=r[1::2,::-1]
                    sg=g.ravel().astype(float);sr=r.ravel().astype(float);se=sr-sg
                    pos=np.arange(64,NPIX,32,dtype=np.int32)
                    pos=pos[(pos%320)>=64]
                    cur=sg[pos];err=se[pos];rx=sr[pos]
                    for lag in range(1,65):
                        prev=sg[pos-lag];v=lag_sums[lag-1]
                        v[0]+=len(pos)
                        v[1]+=cur.sum();v[2]+=prev.sum();v[3]+=(cur*cur).sum()
                        v[4]+=(prev*prev).sum();v[5]+=(cur*prev).sum()
                        v[6]+=err.sum();v[7]+=(err*err).sum();v[8]+=(err*prev).sum()
                        v[9]+=(cur*err).sum()
            stats=hist_stats(hist,ERROR)
            cols=("n_pixels","mean","variance","skewness","excess_kurtosis",
                  "p1","p5","p50","p95","p99")
            pixels.append(dict(rate_ksps=rate,scene=scene,**dict(zip(cols,stats)),
                               rx_zero_fraction=zero/(100*NPIX),rx_255_fraction=full/(100*NPIX),
                               odd_row_rmse=np.sqrt(odd_mse/100),even_row_rmse=np.sqrt(even_mse/100),
                               odd_row_bias=odd_bias/100,even_row_bias=even_bias/100))
            for group in range(12):
                groups.append(dict(rate_ksps=rate,scene=scene,group=group,
                                   mean_mse=group_mse[group]/100))
            for lag,v in enumerate(lag_sums,1):
                n,sc,sp,scc,spp,scp,se,see,sep,sce=v
                ccp=scp/n-sc*sp/n**2
                cvar=scc/n-(sc/n)**2;pvar=spp/n-(sp/n)**2
                ep=sep/n-se*sp/n**2;evar=see/n-(se/n)**2
                sr=sc+se;sr2=scc+2*sce+see;srp=scp+sep
                rcov=srp/n-sr*sp/n**2;rvar=sr2/n-(sr/n)**2
                lags.append(dict(rate_ksps=rate,scene=scene,lag_pixels=lag,
                                 source_autocorrelation=ccp/np.sqrt(cvar*pvar),
                                 error_prev_input_correlation=ep/np.sqrt(evar*pvar),
                                 rx_prev_input_correlation=rcov/np.sqrt(rvar*pvar)))
        print(f"{rate} kSPS scene units complete",flush=True)
    pd.DataFrame(pixels).to_csv(DEST/"pixel_error_by_scene.csv",index=False)
    pd.DataFrame(groups).to_csv(DEST/"group_error_by_scene.csv",index=False)
    pd.DataFrame(lags).to_csv(DEST/"scan_lag_by_scene.csv",index=False)


if __name__=="__main__":run()
