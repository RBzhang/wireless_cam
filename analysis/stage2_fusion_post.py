"""How ideal-keyframe fusion changes with distance from the GOP anchor."""
import numpy as np
import pandas as pd

from analog_data_analysis import OUT,RATES

DEST=OUT/"stage2"


def run():
    x=pd.read_csv(DEST/"fusion_frame_metrics.csv",dtype={"scene":str})
    x["gop_offset"]=x.frame-x.gop_anchor
    x["motion_psnr_gain"]=x.motion_fusion_psnr-x.analog_psnr
    x["static_psnr_gain"]=x.static_fusion_psnr-x.analog_psnr
    x["motion_high_rmse_gain"]=x.analog_high_rmse-x.motion_fusion_high_rmse
    rows=[];rng=np.random.default_rng(17017)
    for (rate,offset),g in x.groupby(["rate_ksps","gop_offset"]):
        seq=g.groupby("scene")[["motion_psnr_gain","static_psnr_gain",
                                "motion_high_rmse_gain"]].mean()
        draws=rng.integers(0,len(seq),size=(2000,len(seq)))
        row=dict(rate_ksps=rate,gop_offset=offset,frames=len(g),scenes=len(seq),
                 motion_psnr_win_fraction=float((g.motion_psnr_gain>0).mean()),
                 static_psnr_win_fraction=float((g.static_psnr_gain>0).mean()),
                 motion_high_rmse_win_fraction=float((g.motion_high_rmse_gain>0).mean()))
        for col in seq:
            a=seq[col].to_numpy();dist=a[draws].mean(1)
            row[f"{col}_mean"]=float(a.mean())
            row[f"{col}_ci95_low"]=float(np.percentile(dist,2.5))
            row[f"{col}_ci95_high"]=float(np.percentile(dist,97.5))
        rows.append(row)
    path=DEST/"fusion_gain_by_gop_offset.csv"
    pd.DataFrame(rows).to_csv(path,index=False)
    print(path)


if __name__=="__main__":run()
