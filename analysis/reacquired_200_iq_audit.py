"""Verify the replacement 200 kSPS IQ/BMP/JSON triplets and GT ordering.

This reads the already collected files only and records hashes so every
downstream table can be tied to the exact replacement capture batch.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, load_gray
from iq_spectrum import FS, files, SELECTED, PATTERNS


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def run():
    gt_reds=np.stack([load_gray(DATA/"GT_320x240"/p) for p in SELECTED])
    rows=[]
    for rate,kind,num,stem in files():
        if rate!=200:continue
        iq=stem.with_suffix(".fc32");bmp=stem.with_suffix(".bmp")
        info=stem.with_suffix(".json")
        meta=json.loads(info.read_text());cap=meta["iq_capture"]
        x=np.memmap(iq,dtype="<c8",mode="r")
        if iq.stat().st_size%8 or not np.isfinite(x).all():raise ValueError(iq)
        if (meta["pixel_rate_hz"]!=200000 or meta["frame_byte_slots"]!=100000 or
            meta["scan_order"]!="serpentine" or cap["sample_rate_hz"]!=FS or
            not cap["window_complete"] or
            len(x)!=cap["sample_index_end_exclusive"]-cap["sample_index_start"]):
            raise ValueError(f"incomplete or mismatched IQ/JSON: {stem}")
        rx=load_gray(bmp)
        gtpath=(DATA/"GT_320x240"/SELECTED[num-1] if kind=="reds" else
                DATA/"test_patterns_320x240"/PATTERNS[num-1])
        gt=load_gray(gtpath)
        rmse=float(np.sqrt(np.mean((rx-gt)**2)))
        if kind=="reds":
            mse=np.mean((gt_reds-rx)**2,axis=(1,2))
            assigned_rank=int(np.where(np.argsort(mse)==num-1)[0][0])+1
            if assigned_rank!=1:raise ValueError(f"selected REDS frame order changed: {stem}")
        else:assigned_rank=np.nan
        rows.append(dict(rate_ksps=rate,kind=kind,number=num,
            iq_relative_path=str(iq.relative_to(DATA)),
            bmp_relative_path=str(bmp.relative_to(DATA)),
            json_relative_path=str(info.relative_to(DATA)),
            gt_relative_path=str(gtpath.relative_to(DATA)),
            iq_samples=len(x),iq_sha256=digest(iq),bmp_sha256=digest(bmp),
            json_sha256=digest(info),paired_rmse_gray=rmse,
            selected_reds_assigned_gt_rank=assigned_rank))
    if len(rows)!=15:raise ValueError(f"expected 15 triplets, found {len(rows)}")
    path=OUT/"reacquired_200_iq_manifest.csv"
    pd.DataFrame(rows).to_csv(path,index=False)
    print(path)


if __name__=="__main__":run()
