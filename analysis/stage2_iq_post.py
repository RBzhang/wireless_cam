"""Derived sideband roll-off measures from saved Stage-2 PSD arrays."""
import csv

import numpy as np
import pandas as pd

from analog_data_analysis import OUT

DEST=OUT/"stage2"


def run():
    base=pd.read_csv(DEST/"iq_reference_metrics.csv")
    rows=[]
    for rec in base.itertuples():
        z=np.load(DEST/"reference_psd_npz"/
                  f"{rec.kind}_{rec.rate_ksps}_{rec.number:04d}.npz")
        f=z["frequency_hz"]
        m=z["measured_modulation_psd"]
        i=z["ideal_modulation_psd"]
        center=float(z["measured_carrier_hz"])
        row=dict(rate_ksps=rec.rate_ksps,kind=rec.kind,number=rec.number,
                 source_snake_lag1_corr=rec.source_snake_lag1_corr)
        for hz in (10000,20000,35000,50000,75000):
            row[f"measured_fraction_above_{hz}_hz"]=(
                float(m[np.abs(f-center)>hz].sum()/m.sum()) if m.sum()>0 else np.nan)
            row[f"ideal_fraction_above_{hz}_hz"]=(
                float(i[np.abs(f)>hz].sum()/i.sum()) if i.sum()>0 else np.nan)
        rows.append(row)
    path=DEST/"iq_sideband_rolloff.csv"
    with path.open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(path)


if __name__=="__main__":run()
