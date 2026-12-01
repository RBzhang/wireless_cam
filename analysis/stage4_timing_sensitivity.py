"""Quantify 1/5/10-us timing-box effect; response samples remain unfiltered."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analog_data_analysis import OUT
from iq_spectrum import FS,files
from stage4_iq import rising_edge_anchor

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analog_v2_protocol import BARKER13,BARKER7,chip_pixels_for_rate


def run():
    dest=OUT/"stage4"
    d=pd.read_csv(dest/"ddc_verification.csv").set_index(["rate_ksps","kind","number"])
    m=pd.read_csv(dest/"marker_timing.csv").set_index(["rate_ksps","kind","number"]).sort_index()
    rows=[]
    for rate,kind,num,stem in files():
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        meta=json.loads(stem.with_suffix(".json").read_text())
        rec=d.loc[(rate,kind,num)]
        # The exact per-byte estimate only affects where the code chip centers
        # are expected; all three timing boxes use the same one.
        chip_samp=chip_pixels_for_rate(rate*1000)*FS/(rate*1000)*float(
            meta["last_samples_per_pixel"])/5
        markers=m.loc[(rate,kind,num)].set_index("group")
        anchors=[("header",rec.header_score_start_sample,BARKER13)]
        for group in (0,11):
            q=markers.loc[group]
            anchors.append((f"marker_{group}",q.marker_sample-q.edge_refinement_samples,BARKER7))
        for name,start,code in anchors:
            values={}
            for n in (1,25,51):
                v,_,count=rising_edge_anchor(x,start,code,chip_samp,rec.refined_if_hz,
                                             smooth_samples=n)
                values[n]=(v,count)
            for n in (1,51):
                rows.append(dict(rate_ksps=rate,kind=kind,number=num,anchor=name,
                    smoothing_samples=n,smoothing_duration_us=n/FS*1e6,
                    anchor_difference_vs_5us_us=(values[n][0]-values[25][0])/FS*1e6,
                    crossing_count=values[n][1]))
    pd.DataFrame(rows).to_csv(dest/"timing_smoothing_sensitivity.csv",index=False)


if __name__=="__main__":run()
