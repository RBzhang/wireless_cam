"""Descriptive spur/quality association in the existing 50 selected IQ images.

The ten different REDS frames per rate are not repeated channel trials; this
table cannot establish causation or overall link reliability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, RATES, load_gray, ssim
from iq_spectrum import SELECTED

DEST=OUT/"stage5"


def run():
    DEST.mkdir(exist_ok=True)
    spur=pd.read_csv(DEST/"spur_all_75.csv")
    spur=spur[spur.kind=="reds"].set_index(["rate_ksps","number"])
    rows=[]
    for rate in RATES:
        for num,rel in enumerate(SELECTED,1):
            gt=load_gray(DATA/"GT_320x240"/rel)
            stem=DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ"/f"received_analog_v2_{num:04d}"
            rx=load_gray(stem.with_suffix(".bmp"))
            mse=float(np.mean((gt-rx)**2))
            s=spur.loc[(rate,num)]
            rows.append(dict(rate_ksps=rate,number=num,gt_path=rel,
                psnr_db=10*np.log10(255**2/mse),ssim=ssim(gt,rx),
                raw_candidate_hz=float(s.raw_candidate_hz),
                spur_to_carrier_db=float(s.spur_to_carrier_db),
                raw_peak_floor_db=float(s.raw_peak_floor_db)))
    q=pd.DataFrame(rows)
    q.to_csv(DEST/"spur_selected_quality.csv",index=False)
    summary=[]
    for rate,g in q.groupby("rate_ksps"):
        summary.append(dict(scope="within_rate",rate_ksps=rate,n_images=len(g),
            psnr_vs_spur_ratio_pearson=float(g.psnr_db.corr(g.spur_to_carrier_db)),
            ssim_vs_spur_ratio_pearson=float(g.ssim.corr(g.spur_to_carrier_db))))
    # Remove rate and source-image means. The residual correlation is only a
    # descriptive within-design association for five rates x ten images.
    z=q.copy()
    for name in ("psnr_db","ssim","spur_to_carrier_db"):
        z[name+"_residual"]=z[name]-z.groupby("rate_ksps")[name].transform("mean")-\
            z.groupby("number")[name].transform("mean")+z[name].mean()
    summary.append(dict(scope="rate_and_image_adjusted",rate_ksps=np.nan,n_images=len(z),
        psnr_vs_spur_ratio_pearson=float(z.psnr_db_residual.corr(z.spur_to_carrier_db_residual)),
        ssim_vs_spur_ratio_pearson=float(z.ssim_residual.corr(z.spur_to_carrier_db_residual))))
    pd.DataFrame(summary).to_csv(DEST/"spur_quality_association.csv",index=False)


if __name__=="__main__":run()
