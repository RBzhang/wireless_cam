"""Re-center existing raw-IQ Welch spectra to measured IF and measure modulation.

For a PSD, S_bb(f) = S_raw(f + f_IF) is exactly the spectral effect of
complex mixing by exp(-j2*pi*f_IF*t). This frequency-axis operation avoids
re-demodulating images. The intentional IF tone is excluded from every OBW.
"""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from analog_data_analysis import OUT
from iq_spectrum import F,FS,NFFT

DEST=OUT/"stage2"
DF=FS/NFFT


def remap_to_baseband(raw_psd,if_hz):
    # IF estimates are FFT-bin centers. Only the captured frequency interval
    # is mapped; no extrapolation outside the 5 MSPS Nyquist band.
    return np.interp(F+if_hz,F,raw_psd,left=np.nan,right=np.nan)


def modulation_psd(payload,padding,notch_hz=1000,threshold_sigma=5,span_hz=100000):
    valid=np.isfinite(payload)&np.isfinite(padding)
    diff=np.where(valid,payload-padding,0)
    off=valid&(np.abs(F)>500000)
    sigma=float(np.median(np.abs(diff[off]))/.6745)
    p=np.maximum(diff-threshold_sigma*sigma,0)
    p[(~valid)|(np.abs(F)<notch_hz)|(np.abs(F)>span_hz)]=0
    return p,sigma


def width(p,pct):
    tot=p.sum()
    if tot<=0:return np.nan
    c=np.cumsum(p)/tot
    return float(np.interp((1+pct)/2,c,F)-np.interp((1-pct)/2,c,F))


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    npz_dest=DEST/"baseband_psd_npz";npz_dest.mkdir(exist_ok=True)
    old=pd.read_csv(OUT/"iq_obw.csv")
    rows=[]
    for rec in old.itertuples():
        z=np.load(OUT/"psd_npz"/f"{rec.kind}_{rec.rate_ksps}_{rec.number:04d}.npz")
        if_hz=float(z["carrier_offset_hz"])
        pay=remap_to_baseband(z["psd_payload_w_hz"],if_hz)
        content=remap_to_baseband(z["psd_content_w_hz"],if_hz)
        full=remap_to_baseband(z["psd_full_w_hz"],if_hz)
        pad=remap_to_baseband(z["psd_padding_w_hz"],if_hz)
        mod,sigma=modulation_psd(pay,pad)
        content_mod,_=modulation_psd(content,pad)
        full_mod,_=modulation_psd(full,pad)
        ref=np.load(DEST/"reference_psd_npz"/f"{rec.kind}_{rec.rate_ksps}_{rec.number:04d}.npz")
        ideal=ref["ideal_modulation_psd"]
        row=dict(rate_ksps=rec.rate_ksps,kind=rec.kind,number=rec.number,
                 measured_if_hz=if_hz,rx_center_frequency_hz=rec.rx_center_frequency_hz,
                 notch_hz=1000,threshold_sigma=5,integration_halfwidth_hz=100000,
                 modulation_power=float(mod.sum()*DF),noise_scale_psd=sigma)
        for pct in (.90,.95,.99):
            row[f"baseband_modulation_obw{int(pct*100)}_hz"]=width(mod,pct)
            row[f"content_excess_modulation_obw{int(pct*100)}_hz"]=width(content_mod,pct)
            row[f"full_excess_modulation_obw{int(pct*100)}_hz"]=width(full_mod,pct)
            row[f"ideal_reference_obw{int(pct*100)}_hz"]=width(ideal,pct)
        for notch in (500,1000,2000,5000):
            for thresh in (3,5,8):
                for span in (50000,100000,250000):
                    test,_=modulation_psd(pay,pad,notch,thresh,span)
                    row[f"obw99_notch{notch}_sigma{thresh}_span{span}_hz"]=width(test,.99)
                    row[f"obw95_notch{notch}_sigma{thresh}_span{span}_hz"]=width(test,.95)
        np.savez_compressed(npz_dest/f"{rec.kind}_{rec.rate_ksps}_{rec.number:04d}.npz",
                            baseband_frequency_hz=F,measured_if_hz=if_hz,
                            payload_psd_w_hz=pay,padding_psd_w_hz=pad,
                            content_psd_w_hz=content,full_psd_w_hz=full,
                            modulation_psd_w_hz=mod,
                            content_excess_modulation_psd_w_hz=content_mod,
                            full_excess_modulation_psd_w_hz=full_mod)
        rows.append(row)
    path=DEST/"baseband_modulation_bandwidth.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    quality=pd.read_csv(OUT/"rate_bandwidth_quality.csv")
    natural=pd.DataFrame(rows).query("kind == 'reds'")
    per_rate=natural.groupby("rate_ksps")[["baseband_modulation_obw90_hz",
        "baseband_modulation_obw95_hz","baseband_modulation_obw99_hz",
        "content_excess_modulation_obw95_hz",
        "full_excess_modulation_obw95_hz"]].median()
    joined=quality.merge(per_rate.reset_index(),on="rate_ksps")
    for pct in (90,95,99):
        key=f"baseband_modulation_obw{pct}_hz"
        joined[f"baseband_modulation_bwt{pct}_hz_s"]=(
            joined[key]*joined["image_pixel_duration_s"])
    joined["content_excess_modulation_bwt95_hz_s"]=(
        joined["content_excess_modulation_obw95_hz"]*joined["content_duration_s"])
    joined["full_excess_modulation_bwt95_hz_s"]=(
        joined["full_excess_modulation_obw95_hz"]*joined["full_frame_duration_s"])
    joined.to_csv(DEST/"baseband_rate_quality_resource.csv",index=False)
    print(path)


if __name__=="__main__":run()
