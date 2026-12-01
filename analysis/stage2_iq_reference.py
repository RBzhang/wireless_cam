"""Existing raw IQ versus ideal zero-memory protocol/phase reference.

The ideal waveform is generated offline from known image bytes and the saved
nine-point receiver calibration curve. It is not a measured transmitter RF
waveform and has no analog rise time, RF impairments or receiver low-pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np
from PIL import Image

from analog_data_analysis import DATA, OUT, load_gray
from iq_spectrum import FS,NFFT,F,WIN,SCALE,files,stage_centers,SELECTED,PATTERNS
sys.path.insert(0,str(OUT.parents[1]))
from analog_v2_protocol import CAL_LEVELS, encode_frame, chip_pixels_for_rate

DEST=OUT/"stage2"
DF=FS/NFFT


def phase_lut(meta):
    curve=np.asarray(meta["calibration_phase_radians"],dtype=float)
    if len(curve)!=9 or np.any(np.diff(curve)<=0):
        raise ValueError("calibration curve is not monotone")
    return np.interp(np.arange(256),CAL_LEVELS,curve)-curve[0]


def ideal_welch(encoded,lut,centers,rate,header_offset):
    power=np.zeros(NFFT)
    for center in centers:
        sample=np.arange(int(center)-NFFT//2,int(center)+NFFT//2)
        byte=np.floor((sample-header_offset)*(rate*1000)/FS).astype(np.int64)
        byte=np.clip(byte,0,len(encoded)-1)
        y=np.exp(1j*lut[encoded[byte]])*WIN
        power+=np.abs(np.fft.fft(y))**2
    return np.fft.fftshift(power/(len(centers)*SCALE))


def carrier_power(psd,center):
    return float(psd[np.abs(F-center)<=1000].sum()*DF)


def sideband_psd(payload,padding,center,threshold_sigma=5,notch_hz=1000,span_hz=100000):
    diff=payload-padding
    outside=np.abs(F-center)>500000
    sigma=float(np.median(np.abs(diff[outside]))/.6745)
    power=np.maximum(diff-threshold_sigma*sigma,0)
    power[(np.abs(F-center)<notch_hz)|(np.abs(F-center)>span_hz)]=0
    return power,sigma


def ideal_sideband_psd(payload,padding,notch_hz=1000,span_hz=100000):
    power=np.maximum(payload-padding,0)
    power[power<np.max(payload)*1e-12]=0
    power[(np.abs(F)<notch_hz)|(np.abs(F)>span_hz)]=0
    return power


def width_from_power(power,center,frac=.99):
    tot=power.sum()
    if tot<=0:return np.nan
    c=np.cumsum(power)/tot
    return float(np.interp((1+frac)/2,c,F)-np.interp((1-frac)/2,c,F))


def template_score(x,encoded,lut,rate,center_hz,header_offset):
    # Known Barker-13 plus nine calibration levels only. This checks whether
    # the carrier candidate is modulated with the known waveform; no image
    # bit/pixel decisions, resynchronization or saved BMP reconstruction.
    chip=chip_pixels_for_rate(rate*1000)
    n=int(round((13+9)*chip*FS/(rate*1000)))
    byte=np.floor(np.arange(n)*(rate*1000)/FS).astype(np.int64)
    ref=np.exp(1j*lut[encoded[byte]])
    ref=ref-ref.mean();ref/=np.linalg.norm(ref)
    rot=np.exp(-2j*np.pi*center_hz*np.arange(n)/FS)
    best=(-1.0,0)
    for lag in range(-500,501,25):
        start=header_offset+lag
        v=np.asarray(x[start:start+n],dtype=np.complex128)*rot
        v-=v.mean()
        den=np.linalg.norm(v)
        score=abs(np.vdot(ref,v))/den if den else 0
        if score>best[0]:best=(float(score),lag)
    return best


def run(smoke=False):
    DEST.mkdir(parents=True,exist_ok=True)
    psd_dest=DEST/"reference_psd_npz";psd_dest.mkdir(exist_ok=True)
    rows=[]
    for j,(rate,kind,num,stem) in enumerate(files()):
        if smoke and (kind,num) not in (("reds",1),("pattern",1),("pattern",5)):continue
        meta=json.loads(stem.with_suffix(".json").read_text())
        rel=SELECTED[num-1] if kind=="reds" else PATTERNS[num-1]
        gtpath=(DATA/"GT_320x240"/rel if kind=="reds" else DATA/"test_patterns_320x240"/rel)
        gt=load_gray(gtpath).astype(np.uint8)
        snake=gt.copy();snake[1::2]=snake[1::2,::-1]
        scan=snake.ravel().astype(float)
        source_corr=np.corrcoef(scan[1:],scan[:-1])[0,1] if scan.std()>0 else np.nan
        encoded=encode_frame(gt,rate*1000)
        lut=phase_lut(meta)
        centers,_=stage_centers(meta,rate)
        hdr=int(meta["iq_capture"]["estimated_header_offset_in_file"])
        ideal_payload=ideal_welch(encoded,lut,centers["payload"],rate,hdr)
        ideal_padding=ideal_welch(encoded,lut,centers["padding"],rate,hdr)
        old=np.load(OUT/"psd_npz"/f"{kind}_{rate}_{num:04d}.npz")
        meas_payload=old["psd_payload_w_hz"]
        meas_padding=old["psd_padding_w_hz"]
        carrier=float(old["carrier_offset_hz"])
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        cand=round(carrier/10000)*10000
        score,lag=template_score(x,encoded,lut,rate,cand,hdr)
        alt_score=np.nan
        if rate==200:
            alt=100000 if cand==20000 else 20000
            alt_score,_=template_score(x,encoded,lut,rate,alt,hdr)
        mside,sigma=sideband_psd(meas_payload,meas_padding,carrier)
        iside=ideal_sideband_psd(ideal_payload,ideal_padding)
        mcar=carrier_power(meas_padding,carrier)
        icar=carrier_power(ideal_padding,0)
        mr=mside.sum()*DF/mcar if mcar else np.nan
        ir=iside.sum()*DF/icar if icar else np.nan
        row=dict(rate_ksps=rate,kind=kind,number=num,gt_relative_path=rel,
                 source_snake_lag1_corr=source_corr,
                 source_snake_difference_energy=float(np.mean(np.diff(scan)**2)),
                 measured_carrier_hz=carrier,template_candidate_hz=cand,
                 known_preamble_score=score,known_preamble_best_lag_samples=lag,
                 alternate_200ksps_score=alt_score,
                 measured_carrier_power=mcar,measured_sideband_power=float(mside.sum()*DF),
                 measured_sideband_to_carrier_ratio=mr,
                 measured_carrier_to_sideband_db=-10*np.log10(mr) if mr>0 else np.nan,
                 ideal_carrier_power=icar,ideal_sideband_power=float(iside.sum()*DF),
                 ideal_sideband_to_carrier_ratio=ir,
                 ideal_carrier_to_sideband_db=-10*np.log10(ir) if ir>0 else np.nan,
                 measured_modulation_obw99_hz=width_from_power(mside,carrier),
                 ideal_modulation_obw99_hz=width_from_power(iside,0),
                 measured_sigma_psd=sigma)
        for notch in (500,1000,2000,5000):
            for threshold in (3,5,8):
                for span in (50000,100000,250000):
                    power,_=sideband_psd(meas_payload,meas_padding,carrier,
                                         threshold_sigma=threshold,notch_hz=notch,span_hz=span)
                    row[f"mod_obw99_notch{notch}_sigma{threshold}_span{span}_hz"]=width_from_power(power,carrier)
        np.savez_compressed(psd_dest/f"{kind}_{rate}_{num:04d}.npz",
                            frequency_hz=F,measured_carrier_hz=carrier,
                            measured_payload_psd=meas_payload,
                            measured_padding_psd=meas_padding,
                            measured_modulation_psd=mside,
                            ideal_payload_psd=ideal_payload,
                            ideal_padding_psd=ideal_padding,
                            ideal_modulation_psd=iside)
        rows.append(row)
        print(f"{j+1}/75 {kind} {rate} #{num}: pilot={score:.3f}, C/S={row['measured_carrier_to_sideband_db']:.1f}dB",flush=True)
    path=DEST/("smoke_iq_reference.csv" if smoke else "iq_reference_metrics.csv")
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(path)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    run(ap.parse_args().smoke)
