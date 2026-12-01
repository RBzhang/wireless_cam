"""Component-specific step/finite-difference impulse metrics from saved IQ steps."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analog_data_analysis import OUT
from stage3_iq import step_metrics


def run():
    dest=OUT/"stage3";d=pd.read_csv(dest/"iq_step_response_metrics.csv")
    rows=[]
    for _,rec in d.iterrows():
        base=dict(rate_ksps=rec.rate_ksps,kind=rec.kind,number=rec.number,
                  pattern=rec.pattern,direction=rec.direction,n_edges=rec.n_edges)
        for component,stem in (("complex_projection","complex_step"),
                               ("amplitude","amplitude_step"),("phase","phase_step")):
            y=np.asarray([rec[f"{stem}_{i}"] for i in range(-8,9)],dtype=float)
            if not np.all(np.isfinite(y)):continue
            row=dict(base,component=component,**step_metrics(y))
            row.update({f"step_{i}":float(y[i+8]) for i in range(-8,9)})
            impulse=np.diff(y)
            row.update({f"finite_difference_impulse_{i}":float(impulse[i+7])
                        for i in range(-7,9)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(dest/"iq_step_response_components.csv",index=False)


if __name__=="__main__":run()
