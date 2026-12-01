"""Offline 5 MSPS DDC, Barker timing, sample-level steps and flat-IQ noise.

Every angle/phase statistic is computed only after per-capture complex DDC.
No online receiver block, saved BMP, or 35 kHz receive filter is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT
from iq_spectrum import FS, files
from stage3_iq import baseband, byte_indices, refinement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analog_v2_protocol import BARKER13, BARKER7, chip_pixels_for_rate

DEST = OUT / "stage4"
NOMINAL_IF = {(100, "reds"): 50000, (100, "pattern"): 50000,
              (200, "reds"): 100000, (200, "pattern"): 100000,
              (300, "reds"): 150000, (300, "pattern"): 150000,
              (400, "reds"): 200000, (400, "pattern"): 200000,
              (500, "reds"): 250000, (500, "pattern"): 250000}
EDGE_OFFSETS = np.arange(-700, 701, dtype=np.int64)  # ±140 us, 0.2 us per point


def code_location(x, expected, code, chip_samp, freq, radius=600):
    """Find code start from all 5 MSPS chip samples, with a local search."""
    starts = np.arange(int(round(expected))-radius, int(round(expected))+radius+1)
    boundaries = np.rint(np.arange(len(code)+1)*chip_samp).astype(np.int64)
    starts = starts[(starts >= 0) & (starts+boundaries[-1] < len(x))]
    if not len(starts):
        return np.nan, np.nan, np.nan
    lo=int(starts[0]); hi=int(starts[-1]+boundaries[-1]+1)
    z=baseband(x,np.arange(lo,hi,dtype=np.int64),freq)
    cs=np.r_[0j,np.cumsum(z)]
    m=np.empty((len(starts),len(code)),dtype=np.complex128)
    p=starts-lo
    for k in range(len(code)):
        m[:,k]=(cs[p+boundaries[k+1]]-cs[p+boundaries[k]])/(boundaries[k+1]-boundaries[k])
    w=np.asarray(code,dtype=float);w-=w.mean()
    centered=m-m.mean(axis=1,keepdims=True)
    den=np.linalg.norm(centered,axis=1)*np.linalg.norm(w)
    scores=abs(m@w)/np.maximum(den,1e-30)
    k=int(np.argmax(scores));best=float(scores[k])
    # Width of the near-optimal location interval is an alignment limit,
    # including finite dynamic response and repeated code plateaus.
    near=starts[scores>=best-.01]
    return float(starts[k]),best,float(near[-1]-near[0])


def estimate_rotation(z, lag):
    if len(z)<=lag:return np.nan
    return float(np.angle(np.vdot(z[:-lag],z[lag:]))*FS/(2*np.pi*lag))


def rising_edge_anchor(x,start,code,chip_samp,freq,smooth_samples=25):
    """Refine a Barker start using its 0->255 half-height crossings.

    A 5 us box average is used only to time the crossings, never on the
    response samples or phase/noise PSD. The common crossing delay is not an
    absolute transmitter-to-receiver propagation delay.
    """
    offsets=[];box=np.ones(smooth_samples)/smooth_samples
    for k in range(1,len(code)):
        if not (code[k-1]<0 and code[k]>0):continue
        edge=int(round(start+k*chip_samp));idx=edge+EDGE_OFFSETS
        if idx[0]<0 or idx[-1]>=len(x):continue
        z=baseband(x,idx,freq)
        pre=z[(EDGE_OFFSETS>=-400)&(EDGE_OFFSETS<=-250)].mean()
        post=z[(EDGE_OFFSETS>=250)&(EDGE_OFFSETS<=400)].mean()
        delta=post-pre
        if abs(delta)<1e-7:continue
        y=np.real((z-pre)*np.conj(delta))/abs(delta)**2
        smooth=np.convolve(y,box,mode="same")
        where=np.flatnonzero((smooth[:-1]<.5)&(smooth[1:]>=.5)&
                             (EDGE_OFFSETS[:-1]>=-300)&(EDGE_OFFSETS[:-1]<=300))
        if len(where):
            j=where[np.argmin(abs(EDGE_OFFSETS[where]))]
            offsets.append(float(EDGE_OFFSETS[j]))
    if not offsets:return float(start),np.nan,0
    return float(start+np.median(offsets)),float(np.std(offsets)),len(offsets)


def map_samples(byte,anchors_byte,anchors_sample):
    arr=np.asarray(byte,dtype=float)
    out=np.interp(arr,anchors_byte,anchors_sample)
    # The last measured marker starts before its own 7-chip code; extrapolate
    # only over the final marker and zero-fill, never across another capture.
    out=np.where(arr>anchors_byte[-1],
                 anchors_sample[-1]+(arr-anchors_byte[-1])*
                 (anchors_sample[-1]-anchors_sample[-2])/(anchors_byte[-1]-anchors_byte[-2]),out)
    return float(out) if arr.ndim==0 else out


def step_numbers(y):
    t=EDGE_OFFSETS/5.0
    mask=t>=-45
    def crossing(level):
        ix=np.flatnonzero(mask & (y>=level))
        return float(t[ix[0]]) if len(ix) else np.nan
    t10,t50,t90=(crossing(v) for v in (.1,.5,.9))
    settle=np.nan
    for j in np.flatnonzero((t>=0)&(t<=120)):
        if np.all(abs(y[j:]-1)<=.1):settle=float(t[j]);break
    return dict(rise_10_90_us=t90-t10 if np.isfinite(t10+t90) else np.nan,
                delay_50_us=t50,settling_us=settle,
                overshoot=float(max(0,np.nanmax(y[t>=0])-1)),
                undershoot=float(max(0,-np.nanmin(y[t<=0]))))


def step_curves(x,freq,anchors_byte,anchors_sample,chip_bytes,valid_markers):
    """Average known Barker edge events in each independently captured IQ."""
    curves={k:[] for k in ((d,c) for d in ("rise","fall")
                                     for c in ("complex","phase","amplitude"))}
    deltas={k:[] for k in curves}
    codes=[(0,BARKER13)]+[(float(b),BARKER7) for b,valid in
                             zip(anchors_byte[1:],valid_markers) if valid]
    for start,code in codes:
        for k in range(1,len(code)):
            if code[k]==code[k-1]:continue
            direction="rise" if code[k]>code[k-1] else "fall"
            edge=int(round(map_samples(start+k*chip_bytes,anchors_byte,anchors_sample)))
            idx=edge+EDGE_OFFSETS
            if idx[0]<0 or idx[-1]>=len(x):continue
            z=baseband(x,idx,freq)
            pre=z[(EDGE_OFFSETS>=-600)&(EDGE_OFFSETS<=-450)].mean()
            post=z[(EDGE_OFFSETS>=450)&(EDGE_OFFSETS<=600)].mean()
            delta=post-pre
            if abs(delta)<1e-7:continue
            curves[(direction,"complex")].append(np.real((z-pre)*np.conj(delta))/abs(delta)**2)
            deltas[(direction,"complex")].append(1.0)
            phase=np.unwrap(np.angle(z));amp=abs(z)
            for component,v,minspan in (("phase",phase,.03),("amplitude",amp,1e-6)):
                a=v[(EDGE_OFFSETS>=-600)&(EDGE_OFFSETS<=-450)].mean()
                b=v[(EDGE_OFFSETS>=450)&(EDGE_OFFSETS<=600)].mean()
                if abs(b-a)>minspan:
                    curves[(direction,component)].append(v-a)
                    deltas[(direction,component)].append(b-a)
    rows=[];aggregate={}
    for (direction,component),values in curves.items():
        if not values:continue
        a=np.asarray(values)
        # Event averaging is the only noise reduction. No temporal filtering.
        d=np.asarray(deltas[(direction,component)])
        strength=abs(d.mean())/(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 and d.std()>0 else np.inf
        if component=="amplitude" and strength<3:continue
        y=np.nanmean(a,axis=0)/d.mean()
        aggregate[(direction,component)]=y
        metrics=step_numbers(y)
        resolved=bool(np.isfinite(metrics["rise_10_90_us"]) and
                      metrics["rise_10_90_us"]>0 and
                      metrics["overshoot"]<.5 and metrics["undershoot"]<.5)
        if component=="amplitude" and not resolved:
            metrics.update(rise_10_90_us=np.nan,delay_50_us=np.nan,settling_us=np.nan)
        rows.append(dict(direction=direction,component=component,n_edges=len(a),
                         plateau_contrast=d.mean(),plateau_contrast_t=strength,
                         timing_resolved=resolved,**metrics))
    return rows,aggregate


def pwelch(z,detrend=False):
    """Two-sided Hann Welch at 5 MSPS, 8192 samples and 50% overlap."""
    nfft=8192;hop=nfft//2
    starts=np.arange(0,len(z)-nfft+1,hop)
    if not len(starts):raise ValueError("short Welch trace")
    win=np.hanning(nfft)
    power=np.zeros(nfft)
    for start in starts:
        v=np.asarray(z[start:start+nfft],dtype=np.complex128)
        if detrend:v=v-v.mean()
        power+=abs(np.fft.fft(v*win))**2
    return np.fft.fftshift(np.fft.fftfreq(nfft,1/FS)),np.fft.fftshift(power/(len(starts)*FS*np.sum(win**2)))


def flat_noise(x,freq,byte,anchors_byte,anchors_sample,rate,kind,num,noise_rows,psd):
    if (kind,num)!=("pattern",1):return
    phases=[]
    for group in range(12):
        first=int(byte[group*20,0]);last=int(byte[(group+1)*20-1,-1])+1
        a=int(round(map_samples(first,anchors_byte,anchors_sample)))+2000
        b=int(round(map_samples(last,anchors_byte,anchors_sample)))-2000
        if b-a<16384:continue
        idx=np.arange(a,b,dtype=np.int64)
        z=baseband(x,idx,freq)  # full 5 MSPS, never naive decimation
        t=np.arange(len(z),dtype=float)/FS
        phase=np.unwrap(np.angle(z));amp=abs(z)
        line=np.polyfit(t-t.mean(),phase,1)
        residual=phase-np.polyval(line,t-t.mean())
        ar=amp-amp.mean()
        f,pp=pwelch(residual,detrend=True);_,ap=pwelch(ar,detrend=True)
        psd.append((rate,group,f,pp,ap))
        phases.append(np.interp(np.linspace(0,len(residual)-1,1024),
                                np.arange(len(residual)),residual))
        var=np.dot(residual,residual)
        acf={f"phase_acf_{k}_samples":float(np.dot(residual[:-k],residual[k:])/var)
             for k in (1,5,25,125,625)}
        noise_rows.append(dict(rate_ksps=rate,kind=kind,number=num,group=group,
                 n_samples=len(z),duration_ms=len(z)/FS*1000,
                 phase_mean_rad=float(np.angle(z.mean())),
                 phase_drift_hz=float(line[0]/(2*np.pi)),
                 phase_residual_sd_rad=float(residual.std()),
                 amplitude_mean=float(amp.mean()),amplitude_residual_sd=float(ar.std()),
                 amplitude_phase_residual_corr=float(np.corrcoef(ar,residual)[0,1]),
                 **acf))
    if len(phases)>1:
        a=np.asarray(phases)
        corr=np.corrcoef(a)
        repeat=float(np.nanmean(corr[np.triu_indices(len(a),1)]))
        for row in noise_rows[-len(phases):]:row["between_group_phase_repeat_corr"]=repeat


def run(smoke=False):
    dest=OUT/("stage4_smoke" if smoke else "stage4");dest.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(OUT/"stage3"/"iq_amplitude_phase_metrics.csv").set_index(["rate_ksps","kind","number"])
    stage2=pd.read_csv(OUT/"stage2"/"baseband_modulation_bandwidth.csv").set_index(["rate_ksps","kind","number"])
    verified=[];markers=[];segments=[];steps=[];curves=[];noise=[];noise_psd=[]
    representative={(100,"pattern",1),(200,"reds",1),(200,"pattern",1),
                    (300,"pattern",1),(400,"pattern",1),(500,"pattern",1)}
    for j,(rate,kind,num,stem) in enumerate(files()):
        if smoke and (rate,kind,num) not in representative:continue
        meta=json.loads(stem.with_suffix(".json").read_text())
        cap=meta["iq_capture"]
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        if len(x)!=cap["sample_index_end_exclusive"]-cap["sample_index_start"]:
            raise ValueError(f"incomplete FC32: {stem}")
        coarse=float(stage2.loc[(rate,kind,num),"measured_if_hz"])
        freq,correction=refinement(x,coarse,meta,rate)
        prior=old.loc[(rate,kind,num)]
        spp=FS/(rate*1000)*float(meta["last_samples_per_pixel"])/5
        chip_bytes=chip_pixels_for_rate(rate*1000);chip_samp=chip_bytes*spp
        hdr_guess=cap["estimated_header_offset_in_file"]+prior.header_lag_samples
        hdr,hscore,hwidth=code_location(x,hdr_guess,BARKER13,chip_samp,freq)
        if not np.isfinite(hdr):continue
        header_score_start=hdr
        hdr,header_crossing_sd,header_crossing_count=rising_edge_anchor(
            x,hdr,BARKER13,chip_samp,freq)
        byte,markerbyte=byte_indices(rate)
        found=[];scores=[];widths=[];edge_corrections=[]
        for group,b in enumerate(markerbyte):
            guess=hdr+b*spp
            sample,score,width=code_location(x,guess,BARKER7,chip_samp,freq)
            if score<.95 or abs(sample-guess)>500:
                wider,wscore,wwidth=code_location(x,guess,BARKER7,chip_samp,freq,radius=5000)
                if wscore>score:
                    sample,score,width=wider,wscore,wwidth
            score_start=sample
            sample,_,nedge=rising_edge_anchor(x,sample,BARKER7,chip_samp,freq)
            edge_corrections.append(sample-score_start)
            found.append(sample);scores.append(score);widths.append(width)
            markers.append(dict(rate_ksps=rate,kind=kind,number=num,group=group,
                 marker_byte=int(b),marker_sample=sample,score=score,
                 independently_detected=bool(score>=.95),
                 location_peak_width_samples=width,
                 edge_refinement_samples=sample-score_start,
                 rising_edges_for_refinement=nedge,
                 single_mapping_sample=guess,one_scale_error_samples=sample-guess))
        valid=np.asarray(scores)>=.95
        anchors_byte=np.r_[0,markerbyte].astype(float)
        anchors_sample=np.r_[hdr,found].astype(float)
        # Only high-scoring anchors are measurements. Any unresolved marker is
        # interpolated or extrapolated for a diagnostic map and flagged below.
        valid_anchors=np.r_[True,valid]
        good=np.flatnonzero(valid_anchors)
        if len(good)<2:raise ValueError((rate,kind,num,"too few confirmed markers"))
        repaired=anchors_sample.copy()
        repaired[~valid_anchors]=np.interp(anchors_byte[~valid_anchors],
                                          anchors_byte[good],anchors_sample[good])
        tail=np.flatnonzero((~valid_anchors)&(np.arange(len(valid_anchors))>good[-1]))
        if len(tail):
            slope=(anchors_sample[good[-1]]-anchors_sample[good[-2]])/(
                    anchors_byte[good[-1]]-anchors_byte[good[-2]])
            repaired[tail]=anchors_sample[good[-1]]+(
                anchors_byte[tail]-anchors_byte[good[-1]])*slope
        anchors_sample=repaired
        for k,row in enumerate(markers[-12:]):
            row["marker_used_sample"]=float(repaired[k+1])
            if not valid[k]:row["one_scale_error_samples"]=np.nan
        if not np.all(np.diff(anchors_sample)>0):raise ValueError((rate,kind,num,"nonmonotone markers"))
        for k in range(12):
            ds=anchors_sample[k+1]-anchors_sample[k]
            db=anchors_byte[k+1]-anchors_byte[k]
            segments.append(dict(rate_ksps=rate,kind=kind,number=num,segment=k,
               byte_start=anchors_byte[k],byte_end=anchors_byte[k+1],
               sample_start=anchors_sample[k],sample_end=anchors_sample[k+1],
               endpoint_measured=bool(valid_anchors[k] and valid_anchors[k+1]),
               samples_per_byte=ds/db if valid_anchors[k] and valid_anchors[k+1] else np.nan,
               clock_offset_ppm=(ds/db/(FS/(rate*1000))-1)*1e6 if
                   valid_anchors[k] and valid_anchors[k+1] else np.nan,
               deviation_from_single_samples=(anchors_sample[k+1]-(hdr+anchors_byte[k+1]*spp))
                   if valid_anchors[k+1] else np.nan))
        # Zero-fill still carries a strong IF tone and may contain interference.
        pstart=max(int(hdr+90000*spp),len(x)-150000);pend=min(len(x),pstart+100000)
        pidx=np.arange(pstart,pend,dtype=np.int64)
        pad=baseband(x,pidx,freq)
        pad_residual=estimate_rotation(pad,250)
        # Constant central portions of each nine-level calibration plateau.
        slopes=[]
        for k in range(9):
            a=int(hdr+(13+k+.3)*chip_samp);b=int(hdr+(13+k+.7)*chip_samp)
            z=baseband(x,np.arange(a,b),freq)
            slopes.append(estimate_rotation(z,min(50,max(1,len(z)//4))))
        # Barker chip stable portions give a third residual-rotation check.
        bslopes=[]
        for start,code in [(hdr,BARKER13)]+[(v,BARKER7) for v,ok in zip(found,valid) if ok]:
            for k in range(len(code)):
                a=int(start+(k+.3)*chip_samp);b=int(start+(k+.7)*chip_samp)
                if b>=len(x):continue
                z=baseband(x,np.arange(a,b),freq)
                bslopes.append(estimate_rotation(z,min(50,max(1,len(z)//4))))
        verified.append(dict(rate_ksps=rate,kind=kind,number=num,
          nominal_if_hz=NOMINAL_IF[(rate,kind)],stage2_if_hz=coarse,
          refined_if_hz=freq,stage3_refined_if_hz=prior.refined_if_hz,
          if_refinement_hz=correction,
          stage3_if_difference_hz=freq-prior.refined_if_hz,
          padding_residual_hz=pad_residual,
          calibration_residual_hz=float(np.nanmedian(slopes)),
          barker_residual_hz=float(np.nanmedian(bslopes)),
          header_sample=hdr,header_score_start_sample=header_score_start,
          header_edge_refinement_samples=hdr-header_score_start,
          header_crossing_sd_samples=header_crossing_sd,
          header_rising_crossings=header_crossing_count,
          header_score=hscore,header_peak_width_samples=hwidth,
          marker_score_min=float(np.min(scores)),marker_score_median=float(np.median(scores)),
          confirmed_markers=int(valid.sum()),
          marker_peak_width_median_samples=float(np.median(widths)),
          marker_edge_refinement_sd_samples=float(np.std(edge_corrections)),
          max_single_mapping_error_samples=float(np.max(abs(np.asarray(found)[valid]-(hdr+markerbyte[valid]*spp)))),
          cumulative_single_mapping_error_samples=float(anchors_sample[-1]-(hdr+markerbyte[-1]*spp))
             if valid[-1] else np.nan))
        srows,scurves=step_curves(x,freq,anchors_byte,anchors_sample,chip_bytes,valid)
        for row in srows:steps.append(dict(rate_ksps=rate,kind=kind,number=num,**row))
        for (direction,component),y in scurves.items():
            curves.extend(dict(rate_ksps=rate,kind=kind,number=num,
                               direction=direction,component=component,
                               time_us=float(t),normalized_response=float(v))
                          for t,v in zip(EDGE_OFFSETS/5,y))
        flat_noise(x,freq,byte,anchors_byte,anchors_sample,rate,kind,num,noise,noise_psd)
        if (rate,kind,num) in representative:
            a=int(hdr+13*chip_samp);idx=np.arange(a,a+20000,dtype=np.int64)
            z=baseband(x,idx,freq)
            # Unfiltered 5 MSPS trace, including the IF rotation before DDC.
            raw=np.asarray(x[idx],dtype=np.complex128)
            np.savez_compressed(dest/f"iq_trace_{rate}_{kind}_{num}.npz",
                 time_s=idx/FS,raw_i=raw.real,raw_q=raw.imag,
                 baseband_i=z.real,baseband_q=z.imag,
                 baseband_phase_rad=np.unwrap(np.angle(z)),
                 if_rotation_phase_rad=2*np.pi*freq*(idx-idx[0])/FS)
            f,praw=pwelch(raw);_,pbb=pwelch(z)
            np.savez_compressed(dest/f"ddc_psd_{rate}_{kind}_{num}.npz",
                                frequency_hz=f,raw_psd=praw,baseband_psd=pbb)
        print(f"{j+1}/75 {rate} {kind} {num}: IF={freq:.1f} Hz, markers min={min(scores):.3f}",flush=True)
    for name,rows in (("ddc_verification.csv",verified),("marker_timing.csv",markers),
                      ("segment_timing.csv",segments),("sample_step_by_capture.csv",steps),
                      ("sample_step_curves.csv",curves),("flat_noise_groups.csv",noise)):
        pd.DataFrame(rows).to_csv(dest/name,index=False)
    if noise_psd:
        np.savez_compressed(dest/"flat_noise_psd.npz",
           rate_ksps=np.asarray([v[0] for v in noise_psd]),
           group=np.asarray([v[1] for v in noise_psd]),
           frequency_hz=noise_psd[0][2],phase_psd=np.asarray([v[3] for v in noise_psd]),
           amplitude_psd=np.asarray([v[4] for v in noise_psd]))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    run(ap.parse_args().smoke)
