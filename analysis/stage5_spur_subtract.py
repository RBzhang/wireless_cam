"""Optional flat-pattern complex-tone subtraction around Barker markers only.

This is an offline diagnostic. Tone amplitude is fitted from the preceding
constant-level group; no received BMP is regenerated and no receiver block is
changed. A drifting, noncoherent spectral bump need not be removable this way.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analog_data_analysis import OUT
from iq_spectrum import FS,files
from stage3_iq import byte_indices
from stage4_iq import step_curves
from stage5_spur import flat_group_intervals,peak
from stage5_steps import estimate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analog_v2_protocol import chip_pixels_for_rate

DEST=OUT/"stage5"


def run():
    DEST.mkdir(exist_ok=True)
    v=pd.read_csv(OUT/"stage4"/"ddc_verification.csv").set_index(
        ["rate_ksps","kind","number"])
    m=pd.read_csv(OUT/"stage4"/"marker_timing.csv")
    rows=[];curves=[];methods=[]
    for rate,kind,num,stem in files():
        if kind!="pattern" or num!=1:continue
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        row=v.loc[(rate,kind,num)];sub=m[(m.rate_ksps==rate)&(m.kind==kind)&(m.number==num)]
        byte,markerbyte=byte_indices(rate)
        anchors_byte=np.r_[0,markerbyte].astype(float)
        anchors_sample=np.r_[float(row.header_sample),sub.sort_values("group").marker_used_sample.to_numpy(float)]
        intervals=flat_group_intervals(rate,sub,float(row.header_sample))
        corrected=np.asarray(x,dtype=np.complex128).copy()
        for group,a,b in intervals:
            gf=peak(x[a:b])[0]
            # The final 20k flat samples are immediately before this group's
            # marker. Apply its fitted tone only across that marker and the
            # ±140-us response windows, never across unrelated content.
            start=max(a,b-20000)
            fit_idx=np.arange(start,b,dtype=np.int64)
            fit_t=fit_idx-a
            amp=np.mean(np.asarray(x[fit_idx],dtype=np.complex128)*
                        np.exp(-2j*np.pi*gf*fit_t/FS))
            marker=int(round(anchors_sample[group+1]))
            chip_bytes=chip_pixels_for_rate(rate*1000)
            chip_samples=chip_bytes*FS/(rate*1000)
            lo=max(0,marker-750);hi=min(len(x),int(marker+7*chip_samples+750))
            idx=np.arange(lo,hi,dtype=np.int64)
            corrected[lo:hi]-=amp*np.exp(2j*np.pi*gf*(idx-a)/FS)
        # Stage-4 procedure, including the same uncorrected header events.
        chip_bytes=chip_pixels_for_rate(rate*1000)
        for label,data in (("raw",x),("tone_subtracted",corrected)):
            stats,mean_curves=step_curves(data,float(row.refined_if_hz),
                anchors_byte,anchors_sample,chip_bytes,np.ones(12,dtype=bool))
            for item in stats:
                if item["component"]=="complex":
                    rows.append(dict(rate_ksps=rate,condition=label,**item))
            for (direction,component),y in mean_curves.items():
                if component!="complex":continue
                t=np.arange(-700,701)/5
                for method in ("first_crossing_guard45","sustained_5us",
                               "monotone_pava","causal_exponential"):
                    t10,t90,rmse,tau=estimate(t,y,method)
                    methods.append(dict(rate_ksps=rate,condition=label,
                        direction=direction,method=method,
                        rise_10_90_us=t90-t10 if np.isfinite(t10+t90) else np.nan,
                        fit_rmse=rmse,fitted_tau_us=tau))
                curves.extend(dict(rate_ksps=rate,condition=label,direction=direction,
                    time_us=t,normalized_response=float(q))
                    for t,q in zip(np.arange(-700,701)/5,y))
        print(f"{rate} kSPS flat Barker tone diagnostic complete",flush=True)
    pd.DataFrame(rows).to_csv(DEST/"flat_marker_tone_subtraction_steps.csv",index=False)
    pd.DataFrame(curves).to_csv(DEST/"flat_marker_tone_subtraction_curves.csv",index=False)
    pd.DataFrame(methods).to_csv(DEST/"flat_marker_tone_subtraction_methods.csv",index=False)


if __name__=="__main__":run()
