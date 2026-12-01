"""Stage-2 spatial/temporal information analysis on all saved REDS frames.

Read-only. The 8x8 low/high split matches stage 1; FFT bands are based on
mean-centered images, so DC brightness is not counted as spatial structure.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, RATES, load_gray, low_high

DEST = OUT / "stage2"
EDGES = np.array([0, 1/32, 1/16, 1/8, 1/4, np.sqrt(.5)], dtype=float)
BANDS = ("b0_0_1over32", "b1_1over32_1over16", "b2_1over16_1over8",
         "b3_1over8_1over4", "b4_1over4_nyquist")
FY = np.fft.fftfreq(240)[:, None]
FX = np.fft.rfftfreq(320)[None, :]
RAD = np.sqrt(FX*FX+FY*FY)
BAND = np.searchsorted(EDGES[1:], RAD, side="left")
BAND = np.minimum(BAND, 4).astype(np.int32)
WEIGHT = np.ones((240, 161), dtype=np.float64)
WEIGHT[:, 1:-1] = 2
ORIENT = np.full((240, 161), 2, dtype=np.int32)  # diagonal/mixed
ORIENT[np.broadcast_to((FX >= 2*np.abs(FY)) & (FX > 0), ORIENT.shape)] = 0
ORIENT[np.broadcast_to((np.abs(FY) >= 2*FX) & (FY != 0), ORIENT.shape)] = 1
ORIENT[0, 0] = 2
CAT = (BAND+5*ORIENT).ravel()
BID = BAND.ravel()
WFLAT = WEIGHT.ravel()


def corr(a, b):
    x=np.asarray(a,dtype=np.float32)-np.mean(a)
    y=np.asarray(b,dtype=np.float32)-np.mean(b)
    den=np.sqrt(np.mean(x*x)*np.mean(y*y))
    return float(np.mean(x*y)/den) if den>0 else np.nan


def spectral_arrays(g, r):
    pg = (g.real*g.real+g.imag*g.imag)*WEIGHT
    pr = (r.real*r.real+r.imag*r.imag)*WEIGHT
    cr = (r*np.conj(g))*WEIGHT
    return pg, pr, cr


def band_rows(pg, pr, cr):
    a = np.bincount(BID, weights=pg.ravel(), minlength=5)
    b = np.bincount(BID, weights=pr.ravel(), minlength=5)
    c = np.bincount(BID, weights=cr.real.ravel(), minlength=5)
    d = np.bincount(BID, weights=cr.imag.ravel(), minlength=5)
    out = {}
    for n, name in enumerate(BANDS):
        out[f"{name}_gt_power"] = a[n]
        out[f"{name}_rx_power"] = b[n]
        out[f"{name}_cross_real"] = c[n]
        out[f"{name}_cross_imag"] = d[n]
        out[f"{name}_nmse"] = (a[n]+b[n]-2*c[n])/a[n] if a[n] else np.nan
        out[f"{name}_cross_coherence"] = (c[n]**2+d[n]**2)/(a[n]*b[n]) if a[n]*b[n] else np.nan
    oa=np.bincount(CAT,weights=pg.ravel(),minlength=15)
    ob=np.bincount(CAT,weights=pr.ravel(),minlength=15)
    oc=np.bincount(CAT,weights=cr.real.ravel(),minlength=15)
    od=np.bincount(CAT,weights=cr.imag.ravel(),minlength=15)
    for orientation,index in (("horizontal",0),("vertical",1)):
        for n in range(5):
            k=5*index+n
            stem=f"{orientation}_b{n}"
            out[f"{stem}_gt_power"]=oa[k]
            out[f"{stem}_rx_power"]=ob[k]
            out[f"{stem}_cross_real"]=oc[k]
            out[f"{stem}_cross_imag"]=od[k]
    # Directional powers at middle/high spatial frequencies (r > 1/16).
    for axis, orient in (("horizontal",0),("vertical",1)):
        mask=(ORIENT==orient)&(BAND>=2)
        aa=pg[mask].sum();bb=pr[mask].sum();cc=cr[mask].sum()
        out[f"{axis}_gt_power"]=aa
        out[f"{axis}_rx_power"]=bb
        out[f"{axis}_cross_real"]=cc.real
        out[f"{axis}_cross_imag"]=cc.imag
        out[f"{axis}_gain_real"]=cc.real/aa if aa else np.nan
        out[f"{axis}_nmse"]=(aa+bb-2*cc.real)/aa if aa else np.nan
    return out


def run(smoke=False):
    DEST.mkdir(parents=True, exist_ok=True)
    paths = sorted((DATA/"GT_320x240").glob("*/*.png"))
    if len(paths)!=27000: raise ValueError(f"expected 27000 GT, got {len(paths)}")
    if smoke: paths=paths[:6]
    file=DEST/("smoke_spatial_metrics.csv" if smoke else "spatial_frame_metrics.csv")
    spectra={r:{"gt":np.zeros((240,161)),"rx":np.zeros((240,161)),
                "cross":np.zeros((240,161),dtype=np.complex128)} for r in RATES}
    prev_scene=None;prev_gt=None;prev_rx={}
    with file.open("w",newline="") as handle:
        writer=None
        for k,gp in enumerate(paths):
            scene=gp.parent.name;frame=int(gp.stem)
            gt=load_gray(gp)
            gl,gh=low_high(gt)
            g=np.fft.rfft2(gt-gt.mean())
            scan=gt.copy();scan[1::2]=scan[1::2,::-1]
            scan=scan.ravel()
            source_lag1=corr(scan[1:],scan[:-1])
            for rate in RATES:
                rp=DATA/"receive_REDS"/f"{rate}KSPS"/scene/(gp.stem+".bmp")
                rx=load_gray(rp)
                rl,rh=low_high(rx)
                r=np.fft.rfft2(rx-rx.mean())
                pg,pr,cr=spectral_arrays(g,r)
                spectra[rate]["gt"]+=pg
                spectra[rate]["rx"]+=pr
                spectra[rate]["cross"]+=cr
                row=dict(rate_ksps=rate,scene=scene,frame=frame,
                         gt_serpentine_lag1_corr=source_lag1,
                         low_pearson=corr(gl,rl),high_pearson=corr(gh,rh),
                         low_nmse=float(np.mean((rl-gl)**2)/np.var(gl)) if np.var(gl)>0 else np.nan,
                         high_nmse=float(np.mean((rh-gh)**2)/np.mean(gh*gh)) if np.mean(gh*gh)>0 else np.nan,
                         low_rmse=float(np.sqrt(np.mean((rl-gl)**2))),
                         high_rmse=float(np.sqrt(np.mean((rh-gh)**2))),
                         temporal_pearson=np.nan,temporal_nmse=np.nan)
                if scene==prev_scene and rate in prev_rx:
                    dg=gt-prev_gt;dr=rx-prev_rx[rate]
                    row["temporal_pearson"]=corr(dg,dr)
                    den=np.mean((dg-dg.mean())**2)
                    row["temporal_nmse"]=float(np.mean((dr-dg)**2)/den) if den>0 else np.nan
                row.update(band_rows(pg,pr,cr))
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
                prev_rx[rate]=rx
            prev_gt=gt;prev_scene=scene
            if (k+1)%3000==0:print(f"{k+1}/{len(paths)} GT frames",flush=True)
    if not smoke:
        for rate, s in spectra.items():
            coh=np.abs(s["cross"])**2/np.maximum(s["gt"]*s["rx"],1e-300)
            np.savez_compressed(DEST/f"spatial_spectrum_{rate}ksps.npz",
                                fx_cycles_per_pixel=FX.ravel(),fy_cycles_per_pixel=FY.ravel(),
                                gt_power=s["gt"],rx_power=s["rx"],cross_spectrum=s["cross"],
                                per_frequency_coherence=coh,radial_band=BAND,orientation=ORIENT)
    print(file,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    run(ap.parse_args().smoke)
