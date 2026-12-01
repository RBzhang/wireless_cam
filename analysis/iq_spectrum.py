"""Welch PSD and occupied-bandwidth measurements of the 75 saved FC32 windows.

Uses raw 5 MSPS IQ only. No receiver filtering or image re-demodulation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analog_data_analysis import DATA, OUT, RATES
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analog_v2_protocol import frame_content_byte_count, chip_pixels_for_rate

FS = 5_000_000
NFFT = 16384
F = np.fft.fftshift(np.fft.fftfreq(NFFT, 1/FS))
WIN = np.hanning(NFFT).astype(np.float64)
SCALE = FS*np.sum(WIN**2)
SELECTED = ("026/00000063.png", "040/00000000.png", "064/00000017.png",
            "069/00000071.png", "092/00000061.png", "160/00000018.png",
            "161/00000094.png", "219/00000052.png", "239/00000085.png",
            "243/00000044.png")
PATTERNS = tuple(p.name for p in sorted((DATA / "test_patterns_320x240").glob("*.png")))


def welch_at(x, centers):
    starts = np.asarray(centers, dtype=np.int64)-NFFT//2
    starts = starts[(starts >= 0) & (starts+NFFT <= x.size)]
    if not len(starts):
        raise ValueError("no complete Welch windows")
    power = np.zeros(NFFT, dtype=np.float64)
    for s in starts:
        y = np.asarray(x[s:s+NFFT], dtype=np.complex128)*WIN
        power += np.abs(np.fft.fft(y))**2
    return np.fft.fftshift(power/(len(starts)*SCALE)), len(starts)


def intervals(lo, hi, n=96):
    if hi-lo < NFFT:
        return np.array([(lo+hi)//2], dtype=int)
    return np.linspace(lo+NFFT//2, hi-NFFT//2, n).astype(int)


def carrier(psd):
    # A narrow high-power peak is located from the observed PSD. Exclude the
    # exact center bin only if it is an isolated DC artifact (not needed here).
    return float(F[np.argmax(psd)])


def excess_power(psd, center, span=1_000_000, remove_carrier=False,
                 floor_factor=1.0):
    # Robust off-signal floor from the outer captured spectrum. Subtract its
    # linear power, then integrate over a broad 2 MHz region around the
    # measured carrier. Repeat at 0.5 and full Nyquist for sensitivity.
    outer = np.abs(F-center) > 700_000
    floor = float(np.median(psd[outer]))
    p = np.maximum(psd-floor*floor_factor, 0)
    mask = np.abs(F-center) <= span
    if remove_carrier:
        # Instrumental carrier line and the two adjacent leakage bins: ±1 kHz.
        mask &= np.abs(F-center) > 1000
    p = np.where(mask, p, 0)
    return p, floor


def obw(psd, center, pct, span=1_000_000, remove_carrier=False,
        floor_factor=1.0):
    if remove_carrier:
        # This is explicitly a *local modulation-sideband* measure, never the
        # conventional OBW. A 3 dB above-floor threshold rejects integrated
        # noise after a ±1 kHz carrier notch. The 200 kHz window is wider than
        # the sidebands visible in these captures; sensitivity is saved below.
        floor = float(np.median(psd[np.abs(F-center)>700_000]))
        p = np.maximum(psd-2*floor, 0)
        p[(np.abs(F-center)>span) | (np.abs(F-center)<1000)] = 0
    else:
        p, floor = excess_power(psd, center, span, floor_factor=floor_factor)
    tot = p.sum()
    if tot <= 0: return float("nan"), float("nan"), floor
    cum = np.cumsum(p)/tot
    lo = float(np.interp((1-pct)/2, cum, F))
    hi = float(np.interp((1+pct)/2, cum, F))
    return hi-lo, tot*FS/NFFT, floor


def modulation_obw(payload_psd, padding_psd, center, pct, span=100_000):
    # Padding carries the CW and persistent spurs, so it is a measured
    # spectral baseline, not assumed RF silence. Difference is thresholded by
    # five robust off-signal noise scales, then the ±1 kHz carrier is notched.
    diff=payload_psd-padding_psd
    sigma=float(np.median(np.abs(diff[np.abs(F-center)>500_000]))/.6745)
    p=np.maximum(diff-5*sigma,0)
    p[(np.abs(F-center)>span)|(np.abs(F-center)<1000)]=0
    total=p.sum()
    if total<=0:return float('nan')
    cum=np.cumsum(p)/total
    return float(np.interp((1+pct)/2,cum,F)-np.interp((1-pct)/2,cum,F))


def target_associated_psd(stage_psd,padding_psd,center):
    # Stationary spectrum in the transmitted zero-fill interval is a measured
    # reference, not RF silence. Keep its measured carrier line and add only
    # stage-specific excess power above a robust 5-sigma difference floor.
    # Integrate across all captured bins; no arbitrary narrow band is imposed.
    diff=stage_psd-padding_psd
    sigma=float(np.median(np.abs(diff[np.abs(F-center)>500_000]))/.6745)
    p=np.maximum(diff-5*sigma,0)
    line=np.abs(F-center)<1000
    p[line]=padding_psd[line]
    return p


def obw_from_power(p,pct):
    if p.sum()<=0:return float('nan')
    cum=np.cumsum(p)/p.sum()
    return float(np.interp((1+pct)/2,cum,F)-np.interp((1-pct)/2,cum,F))


def stage_centers(meta, rate, n=96):
    cap = meta["iq_capture"]
    start = int(cap["estimated_header_offset_in_file"])
    spp = FS/(rate*1000)
    chip = chip_pixels_for_rate(rate*1000)
    payload = []
    marker_centers=[]
    sync = [(start, start+int((13+9)*chip*spp))]
    byte = (13+9)*chip
    for _ in range(12):
        # group guard (one chip), 20*320 useful pixels, Barker-7 marker
        sync.append((start+int(byte*spp), start+int((byte+chip)*spp)))
        byte += chip
        payload.append((start+int(byte*spp), start+int((byte+6400)*spp)))
        byte += 6400
        sync.append((start+int(byte*spp), start+int((byte+7*chip)*spp)))
        marker_centers.append(start+int((byte+3.5*chip)*spp))
        byte += 7*chip
    if byte != frame_content_byte_count(rate*1000):
        raise AssertionError((byte, rate))
    full = intervals(start, min(start+int(100000*spp),
                                cap["sample_index_end_exclusive"]-cap["sample_index_start"]), n)
    pad = intervals(start+int(byte*spp)+NFFT//2, start+int(100000*spp)-NFFT//2, n)
    # Sample evenly across the 12 payload groups rather than oversampling one.
    pay = np.concatenate([intervals(a, b, max(4, n//12)) for a,b in payload])
    syn = np.concatenate([intervals(a,b,max(1,n//len(sync))) for a,b in sync if b-a >= NFFT])
    content=intervals(start,start+int(byte*spp),n)
    return dict(full=full, content=content, payload=pay, sync=syn,
                marker_context=np.asarray(marker_centers),padding=pad), byte


def files():
    for rate in RATES:
        for kind, folder, count in (("reds", DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ", 10),
                                    ("pattern", DATA/"IQ_test"/f"{rate}K_test_IQ", 5)):
            for i in range(1, count+1):
                stem = folder/f"received_analog_v2_{i:04d}"
                yield rate,kind,i,stem


def run(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    psd_dir=OUT/"psd_npz";psd_dir.mkdir(exist_ok=True)
    rows=[]
    for j,(rate,kind,num,stem) in enumerate(files()):
        if smoke and j not in (0,10,15,30,45,60,70): continue
        meta=json.loads(stem.with_suffix(".json").read_text())
        cap=meta["iq_capture"]
        path=stem.with_suffix(".fc32")
        if path.stat().st_size%8 or not cap["window_complete"] or cap["sample_rate_hz"]!=FS:
            raise ValueError(f"bad IQ metadata or byte count: {path}")
        x=np.memmap(path,dtype="<c8",mode="r")
        expected=cap["sample_index_end_exclusive"]-cap["sample_index_start"]
        if x.size!=expected or not np.isfinite(x).all():
            raise ValueError(f"incomplete or nonfinite IQ: {path}")
        centers, content_bytes=stage_centers(meta,rate)
        psds={};counts={}
        for stage, cc in centers.items():
            psds[stage],counts[stage]=welch_at(x,cc)
        ctr=carrier(psds["payload"])
        carrier_bin=int(np.argmin(np.abs(F-ctr)))
        row=dict(rate_ksps=rate,kind=kind,number=num,
                 gt_relative_path=(SELECTED[num-1] if kind=="reds" else PATTERNS[num-1]),
                 iq_path=str(path.relative_to(DATA)),iq_samples=x.size,
                 carrier_offset_hz=ctr,rx_center_frequency_hz=cap["rx_center_frequency_hz"],
                 payload_duration_s=76800/(rate*1000),
                 content_duration_s=content_bytes/(rate*1000),
                 full_frame_duration_s=100000/(rate*1000),
                 stage_payload_windows=counts["payload"],stage_full_windows=counts["full"],
                 stage_content_windows=counts["content"],
                 stage_padding_windows=counts["padding"],stage_sync_windows=counts["sync"],
                 stage_marker_context_windows=counts["marker_context"])
        row["padding_to_payload_carrier_power_ratio"]=float(
            psds["padding"][carrier_bin]/psds["payload"][carrier_bin])
        for stage, psd in psds.items():
            target=target_associated_psd(psd,psds["padding"],ctr)
            for frac in (.90,.95,.99):
                bw, power, floor=obw(psd,ctr,frac)
                row[f"{stage}_obw{int(frac*100)}_hz"]=bw
                row[f"{stage}_target_obw{int(frac*100)}_hz"]=obw_from_power(target,frac)
                if stage=="payload":
                    row[f"payload_obw{int(frac*100)}_per_rate"]=bw/(rate*1000)
                    row[f"payload_obw{int(frac*100)}_bwt_hz_s"]=bw*row["payload_duration_s"]
                if stage=="content":
                    row[f"content_obw{int(frac*100)}_bwt_hz_s"]=bw*row["content_duration_s"]
                if stage=="full":
                    row[f"full_obw{int(frac*100)}_bwt_hz_s"]=bw*row["full_frame_duration_s"]
            row[f"{stage}_noise_floor_w_hz"]=floor
            row[f"{stage}_excess_power_w"]=power
        for span in (250_000,1_000_000,2_500_000):
            row[f"payload_obw99_span{span}_hz"]=obw(psds["payload"],ctr,.99,span)[0]
        row["payload_capture_wide_obw99_hz"]=obw(psds["payload"],ctr,.99,float('inf'))[0]
        row["full_capture_wide_obw99_hz"]=obw(psds["full"],ctr,.99,float('inf'))[0]
        for factor in (.5,1.0,2.0):
            row[f"payload_obw99_floor_factor{factor:g}_hz"]=obw(
                psds["payload"],ctr,.99,floor_factor=factor)[0]
        for frac in (.90,.95,.99):
            row[f"payload_carrier_removed_obw{int(frac*100)}_hz"]=modulation_obw(
                psds["payload"],psds["padding"],ctr,frac)
        row["payload_target_obw99_per_rate"]=row["payload_target_obw99_hz"]/(rate*1000)
        row["payload_modulation_obw99_per_rate"]=row["payload_carrier_removed_obw99_hz"]/(rate*1000)
        for span in (50_000,100_000,250_000):
            row[f"payload_carrier_removed_obw99_span{span}_hz"]=modulation_obw(
                psds["payload"],psds["padding"],ctr,.99,span=span)
        np.savez_compressed(psd_dir/f"{kind}_{rate}_{num:04d}.npz",
                            frequency_hz=F,**{f"psd_{k}_w_hz":v for k,v in psds.items()},
                            **{f"target_{k}_w_hz":target_associated_psd(v,psds["padding"],ctr)
                               for k,v in psds.items()},
                            carrier_offset_hz=ctr)
        rows.append(row)
        print(f"{j+1}/75 {rate} {kind} {num} carrier={ctr/1000:.1f}kHz OBW99={row['payload_obw99_hz']/1000:.1f}kHz",flush=True)
    dest=OUT/("smoke_iq_obw.csv" if smoke else "iq_obw.csv")
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f"wrote {dest}")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args();run(args.smoke)
