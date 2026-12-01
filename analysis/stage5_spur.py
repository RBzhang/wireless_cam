"""Read-only two-sided IQ spur audit at the original 5 MSPS sample rate.

The output is a diagnostic spectrum, not a modified receiver or RF calibration.
All PSD powers are in arbitrary digital-sample squared per Hz.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analog_data_analysis import OUT
from iq_spectrum import FS, files
from stage3_iq import baseband, byte_indices
from stage4_iq import map_samples, pwelch

DEST = OUT / "stage5"


def welch(x, nfft=65536, hop=None):
    hop = nfft // 2 if hop is None else hop
    w = np.hanning(nfft)
    p = np.zeros(nfft, dtype=np.float64)
    count = 0
    for start in range(0, len(x) - nfft + 1, hop):
        v = np.asarray(x[start:start+nfft], dtype=np.complex128)
        p += abs(np.fft.fft(v*w))**2
        count += 1
    if not count:
        raise ValueError("IQ interval shorter than Welch window")
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1/FS))
    return f, np.fft.fftshift(p/(count*FS*np.sum(w*w))), count


def peak(x, lo=-9000, hi=-3000):
    """Full interval Hann FFT, zero padded for interpolation, never resolution claims."""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(max(n, 4*n))))
    w = np.hanning(n)
    v = np.asarray(x, dtype=np.complex128)*w
    p = abs(np.fft.fft(v, n=nfft))**2/(FS*np.dot(w,w))
    ff = np.fft.fftfreq(nfft, 1/FS)
    band = np.flatnonzero((ff>=lo)&(ff<=hi))
    j = int(band[np.argmax(p[band])])
    # Three-point parabolic interpolation of log power. The independent
    # Rayleigh resolution is FS/n, regardless of zero padding.
    y = np.log(np.maximum(p[(np.array([j-1,j,j+1])%nfft)],1e-300))
    off = .5*(y[0]-y[2])/(y[0]-2*y[1]+y[2]) if y[0]-2*y[1]+y[2] else 0.
    off = float(np.clip(off,-.5,.5))
    freq = float(ff[j] + off*FS/nfft)
    floorband = ((ff>=-20000)&(ff<=-12000))|((ff>=-2000)&(ff<=10000))
    floor = float(np.median(p[floorband]))
    near = (ff>=freq-300)&(ff<=freq+300)
    excess = float(np.maximum(p[near]-floor,0).sum()*FS/nfft)
    return freq, float(p[j]), floor, excess, FS/n


def peak_psd(f,p,lo=-9000,hi=-3000):
    band=np.flatnonzero((f>=lo)&(f<=hi))
    j=int(band[np.argmax(p[band])])
    y=np.log(np.maximum(p[j-1:j+2],1e-300))
    off=.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2]) if y[0]-2*y[1]+y[2] else 0.
    freq=float(f[j]+np.clip(off,-.5,.5)*(f[1]-f[0]))
    floorband=((f>=-20000)&(f<=-12000))|((f>=-2000)&(f<=10000))
    floor=float(np.median(p[floorband]))
    near=(f>=freq-300)&(f<=freq+300)
    return freq,float(p[j]),floor,float(np.maximum(p[near]-floor,0).sum()*(f[1]-f[0])),float(f[1]-f[0])


def flat_group_intervals(rate, marker_frame, header):
    byte, markerbyte = byte_indices(rate)
    rows = marker_frame.sort_values("group")
    anchors_byte = np.r_[0,markerbyte].astype(float)
    anchors_sample = np.r_[header,rows.marker_used_sample.to_numpy(float)]
    intervals=[]
    for g in range(12):
        first=int(byte[g*20,0]);last=int(byte[(g+1)*20-1,-1])+1
        a=int(round(map_samples(first,anchors_byte,anchors_sample)))+2000
        b=int(round(map_samples(last,anchors_byte,anchors_sample)))-2000
        intervals.append((g,a,b))
    return intervals


def run(smoke=False):
    global DEST
    DEST=OUT/("stage5_smoke" if smoke else "stage5")
    DEST.mkdir(parents=True,exist_ok=True)
    v=pd.read_csv(OUT/"stage4"/"ddc_verification.csv").set_index(
        ["rate_ksps","kind","number"])
    m=pd.read_csv(OUT/"stage4"/"marker_timing.csv")
    all_rows=[];group_rows=[];compare=[]
    for idx,(rate,kind,num,stem) in enumerate(files()):
        if smoke and num!=1:continue
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        meta=json.loads(stem.with_suffix(".json").read_text())
        cap=meta["iq_capture"]
        if len(x)!=cap["sample_index_end_exclusive"]-cap["sample_index_start"]:
            raise ValueError(f"incomplete capture {stem}")
        row=v.loc[(rate,kind,num)]
        f,p,nwin=welch(x)
        pf,pp,fl,ex,res=peak(x[max(0,len(x)-150000):len(x)-50000])
        # The last 100k raw samples are a stationary protocol interval, not
        # assumed RF silence. The whole capture PSD is retained separately.
        global_freq,global_psd,global_floor,global_excess,global_res=peak_psd(f,p)
        carrier=(f>=float(row.refined_if_hz)-1000)&(f<=float(row.refined_if_hz)+1000)
        carrier_power=float(p[carrier].sum()*(f[1]-f[0]))
        all_rows.append(dict(rate_ksps=rate,kind=kind,number=num,
            refined_if_hz=float(row.refined_if_hz),
            raw_candidate_hz=global_freq,raw_candidate_psd=global_psd,
            raw_local_floor_psd=global_floor,
            raw_peak_floor_db=10*np.log10(global_psd/global_floor),
            raw_excess_power_600hz=global_excess,
            target_carrier_power_2khz=carrier_power,
            spur_to_carrier_db=10*np.log10(max(global_excess,1e-30)/max(carrier_power,1e-30)),
            raw_full_capture_resolution_hz=global_res,
            padding_candidate_hz=pf,padding_peak_floor_db=10*np.log10(pp/fl),
            padding_resolution_hz=res,predicted_ddc_spur_hz=global_freq-float(row.refined_if_hz),
            within_35khz_after_ddc=abs(global_freq-float(row.refined_if_hz))<35000,
            welch_windows=nwin))
        if kind=="pattern" and num==1:
            sub=m[(m.rate_ksps==rate)&(m.kind==kind)&(m.number==num)]
            intervals=flat_group_intervals(rate,sub,float(row.header_sample))
            for group,a,b in intervals:
                gf,gp,gfloor,gex,gres=peak(x[a:b])
                group_rows.append(dict(rate_ksps=rate,group=group,n_samples=b-a,
                    duration_ms=(b-a)/FS*1000,raw_candidate_hz=gf,
                    raw_peak_floor_db=10*np.log10(gp/gfloor),
                    raw_excess_power_600hz=gex,rayleigh_resolution_hz=gres))
            # Explicitly retain positive and negative complex frequencies.
            # DDC is frequency translation only; no lowpass is applied.
            start=max(0,int(row.header_sample));end=min(len(x),start+int(0.2*FS))
            raw=np.asarray(x[start:end],dtype=np.complex128)
            z=baseband(x,np.arange(start,end,dtype=np.int64),float(row.refined_if_hz))
            fr,pr,_=welch(raw);fb,pb,_=welch(z)
            np.savez_compressed(DEST/f"two_sided_psd_{rate}_flat.npz",
                frequency_hz=fr,raw_psd=pr,baseband_psd=pb,
                refined_if_hz=float(row.refined_if_hz),nfft=65536,sample_rate_hz=FS)
            # A fitted narrow complex tone is an optional subtraction
            # diagnostic on flat-group samples, not a new received image.
            # The fit is held out on every second half of the group.
            for group,a,b in intervals:
                n=b-a;t=np.arange(n,dtype=np.float64)
                gf=peak(x[a:a+n//2])[0]
                e=np.exp(-2j*np.pi*gf*t/FS)
                half=n//2
                amp=np.mean(np.asarray(x[a:a+half],complex)*e[:half])
                hold=np.asarray(x[a+half:b],complex)
                tone=amp*np.conj(e[half:])
                before=float(np.mean(abs(hold)**2))
                after=float(np.mean(abs(hold-tone)**2))
                idx=np.arange(a+half,b,dtype=np.int64)
                rotated=np.exp(-2j*np.pi*float(row.refined_if_hz)*idx/FS)
                def phase_metrics(v):
                    phase=np.unwrap(np.angle(v*rotated))
                    tt=np.arange(len(phase),dtype=float)/FS
                    residual=phase-np.polyval(np.polyfit(tt-tt.mean(),phase,1),tt-tt.mean())
                    ff,ps=pwelch(residual,detrend=True)
                    target=float(row.refined_if_hz)-gf
                    near=(ff>=target-1500)&(ff<=target+1500)
                    return float(residual.std()),float(ps[near].sum()*(ff[1]-ff[0]))
                phase_before,band_before=phase_metrics(hold)
                phase_after,band_after=phase_metrics(hold-tone)
                compare.append(dict(rate_ksps=rate,group=group,fit_frequency_hz=gf,
                    fitted_tone_amplitude=abs(amp),heldout_total_power_before=before,
                    heldout_total_power_after=after,
                    heldout_power_change_pct=100*(after/before-1),
                    heldout_phase_sd_before_rad=phase_before,
                    heldout_phase_sd_after_rad=phase_after,
                    heldout_phase_band_power_before=band_before,
                    heldout_phase_band_power_after=band_after))
        print(f"{idx+1}/75 {rate} {kind} {num}: {global_freq:.1f} Hz",flush=True)
    pd.DataFrame(all_rows).to_csv(DEST/"spur_all_75.csv",index=False)
    pd.DataFrame(group_rows).to_csv(DEST/"spur_flat_groups.csv",index=False)
    pd.DataFrame(compare).to_csv(DEST/"spur_tone_heldout_diagnostic.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
