"""Equivalent amplitude/phase, step and noise diagnostics from 75 saved FC32 files.

The measured IF is removed offline for analysis. These are equivalent received
complex values in arbitrary USRP units, not RF power or antenna reflection
coefficients. Saved BMPs and decoder are never touched.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,load_gray
from iq_spectrum import FS,files,SELECTED,PATTERNS

sys.path.insert(0,str(OUT.parents[1]))
from analog_v2_protocol import BARKER7,CAL_LEVELS,chip_pixels_for_rate

DEST=OUT/"stage3"


def refinement(x,coarse,meta,rate):
    """Refine the IF using a constant zero-fill interval, never as RF silence."""
    hdr=int(meta["iq_capture"]["estimated_header_offset_in_file"])
    spp=FS/(rate*1000)
    end=min(len(x)-10000,int(hdr+100000*spp))
    start=max(int(end-100000),int(hdr+90000*spp))
    idx=np.arange(start,end,4,dtype=np.int64)
    if len(idx)<4000:return coarse,np.nan
    z=np.asarray(x[idx],dtype=np.complex128)*np.exp(-2j*np.pi*coarse*idx/FS)
    lag=250
    delta=np.angle(np.vdot(z[:-lag],z[lag:]))*FS/(2*np.pi*4*lag)
    return float(coarse+delta),float(delta)


def baseband(x,idx,freq):
    idx=np.asarray(idx,dtype=np.int64)
    if np.any(idx<0) or np.any(idx>=len(x)):raise ValueError("IQ sample out of bounds")
    return np.asarray(x[idx],dtype=np.complex128)*np.exp(-2j*np.pi*freq*idx/FS)


def mean_window(x,start,end,freq):
    a=int(np.floor(start+.25*(end-start)))
    b=int(np.ceil(start+.75*(end-start)))
    z=baseband(x,np.arange(a,b),freq)
    return z


def byte_indices(rate):
    chip=chip_pixels_for_rate(rate*1000)
    pos=(13+9)*chip
    out=np.empty((240,320),dtype=np.int32);markers=[]
    for group in range(12):
        pos+=chip
        out[group*20:(group+1)*20]=np.arange(pos,pos+6400).reshape(20,320)
        pos+=6400;markers.append(pos);pos+=7*chip
    return out,np.asarray(markers,dtype=np.int32)


def pixel_complex(x,byte,header,spp,freq):
    center=np.rint(header+(byte.astype(np.float64)+.5)*spp).astype(np.int64)
    n=max(1,int(round(.2*spp)))
    z=sum(baseband(x,center+k,freq) for k in range(-n,n+1))/(2*n+1)
    return z


def simple_psd(v,sample_rate,nfft=4096):
    win=np.hanning(nfft);n=len(v)//nfft
    if not n:return np.full(nfft//2+1,np.nan)
    a=np.asarray(v[:n*nfft]).reshape(n,nfft)
    return np.mean(abs(np.fft.rfft(a*win,axis=1))**2,axis=0)/(sample_rate*np.sum(win**2))


def correlation_time(v,lags):
    v=np.asarray(v,dtype=float);v=v-v.mean();den=np.dot(v,v)
    return [float(np.dot(v[:-k],v[k:])/den) if k<len(v) and den else np.nan for k in lags]


def allan_phase_rate(phase,dt,m):
    # Allan deviation of average phase rate, in rad/s, over nonoverlapping tau.
    if len(phase)<3*m:return np.nan
    p=phase[:len(phase)//m*m].reshape(-1,m).mean(1)
    f=np.diff(p)/(m*dt)
    return float(np.sqrt(.5*np.mean(np.diff(f)**2))) if len(f)>1 else np.nan


def step_metrics(y):
    # y is normalized with pre/post plateaus; offset -8..+8, transition at 0.
    x=np.arange(-8,9)
    def crossing(level):
        t=np.flatnonzero(y>=level)
        if not len(t):return np.nan
        j=int(t[0]);return float(x[j])
    t10,t50,t90=(crossing(v) for v in (.1,.5,.9))
    settle=np.nan
    for j in range(8,len(y)):
        if np.all(np.abs(y[j:]-1)<.1):settle=float(x[j]);break
    return dict(rise_10_90_pixels=t90-t10 if np.isfinite(t10+t90) else np.nan,
                effective_delay_50_pixels=t50,settling_pixels=settle,
                overshoot_fraction=float(max(0,np.max(y[8:])-1)),
                undershoot_fraction=float(max(0,-np.min(y))))


def step_events(gt,z):
    snake=gt.copy();snake[1::2]=snake[1::2,::-1]
    out=[]
    for row in range(240):
        g=snake[row].astype(float);y=z[row]
        d=np.diff(g)
        for col in np.flatnonzero(np.abs(d)>=64)+1:
            if col<9 or col>311:continue
            pre=g[col-6:col];post=g[col:col+6]
            if max(np.std(pre),np.std(post))>12 or abs(post.mean()-pre.mean())<64:continue
            yy=y[col-8:col+9]
            y0=np.mean(yy[:6]);y1=np.mean(yy[-6:])
            if abs(y1-y0)<1e-9:continue
            dvec=y1-y0
            proj=np.real((yy-y0)*np.conj(dvec))/(abs(dvec)**2)
            amp=np.abs(yy);amp0=np.mean(amp[:6]);amp1=np.mean(amp[-6:])
            phase=np.unwrap(np.angle(yy));ph0=np.mean(phase[:6]);ph1=np.mean(phase[-6:])
            ampcurve=(amp-amp0)/(amp1-amp0) if abs(amp1-amp0)>1e-9 else np.full(17,np.nan)
            phcurve=(phase-ph0)/(ph1-ph0) if abs(ph1-ph0)>.01 else np.full(17,np.nan)
            out.append((int(d[col-1]>0),proj,ampcurve,phcurve,abs(d[col-1])))
    return out


def run(smoke=False):
    global DEST
    DEST=OUT/("stage3_smoke" if smoke else "stage3")
    DEST.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(OUT/"stage2"/"iq_reference_metrics.csv").set_index(["rate_ksps","kind","number"])
    bb=pd.read_csv(OUT/"stage2"/"baseband_modulation_bandwidth.csv").set_index(["rate_ksps","kind","number"])
    captures=[];levels=[];markers=[];noise=[];steps=[];traces=[]
    for j,(rate,kind,num,stem) in enumerate(files()):
        if smoke and (rate,kind,num) not in ((100,"pattern",1),(100,"pattern",3),(100,"pattern",5),
                                            (500,"pattern",1),(500,"pattern",5),(200,"reds",1)):continue
        meta=json.loads(stem.with_suffix(".json").read_text());cap=meta["iq_capture"]
        x=np.memmap(stem.with_suffix(".fc32"),dtype="<c8",mode="r")
        if x.size!=cap["sample_index_end_exclusive"]-cap["sample_index_start"]:raise ValueError(stem)
        ix=(rate,kind,num);coarse=float(bb.loc[ix,"measured_if_hz"])
        freq,delta=refinement(x,coarse,meta,rate)
        lag=float(ref.loc[ix,"known_preamble_best_lag_samples"])
        hdr=int(cap["estimated_header_offset_in_file"]+lag)
        spp=FS/(rate*1000)*float(meta["last_samples_per_pixel"])/5
        chip=chip_pixels_for_rate(rate*1000)
        # The first 13 Barker chips precede nine 160 us calibration plateaus.
        zlevels=[]
        for k,gray in enumerate(CAL_LEVELS):
            a=hdr+(13+k)*chip*spp;b=hdr+(14+k)*chip*spp
            z=mean_window(x,a,b,freq)
            mu=z.mean();zlevels.append(mu)
            p=np.angle(z*np.conj(mu));a=np.abs(z)
            levels.append(dict(rate_ksps=rate,kind=kind,number=num,gray=int(gray),
                               amplitude_mean=float(a.mean()),amplitude_sd=float(a.std()),
                               phase_mean_rad=float(np.angle(mu)),
                               phase_residual_sd_rad=float(p.std()),
                               complex_real=float(mu.real),complex_imag=float(mu.imag),
                               n_samples=len(z)))
        zlevels=np.asarray(zlevels)
        amp=np.abs(zlevels);phase=np.unwrap(np.angle(zlevels))
        center=zlevels.mean();cov=np.cov(np.stack((zlevels.real,zlevels.imag)))
        captures.append(dict(rate_ksps=rate,kind=kind,number=num,measured_if_hz=coarse,
                             refined_if_hz=freq,if_refinement_hz=delta,header_lag_samples=lag,
                             effective_samples_per_byte=spp,iq_amplitude_range=float(np.ptp(amp)),
                             relative_modulation_depth=float(np.ptp(amp)/np.mean(amp)),
                             iq_phase_range_rad=float(np.ptp(phase)),
                             gray_amplitude_corr=float(np.corrcoef(CAL_LEVELS,amp)[0,1]),
                             gray_phase_corr=float(np.corrcoef(CAL_LEVELS,phase)[0,1]),
                             amplitude_phase_coupling=float(np.corrcoef(amp,phase)[0,1]),
                             iq_cov_ii=float(cov[0,0]),iq_cov_iq=float(cov[0,1]),
                             iq_cov_qq=float(cov[1,1]),
                             mean_complex_amplitude=float(abs(center))))
        byte,markerpos=byte_indices(rate)
        for group,mark in enumerate(markerpos):
            hi=[];lo=[]
            for k,b in enumerate(BARKER7):
                a=hdr+(mark+k*chip)*spp;end=a+chip*spp
                z=mean_window(x,a,end,freq)
                (hi if b>0 else lo).append(z.mean())
            h=np.mean(hi);l=np.mean(lo)
            markers.append(dict(rate_ksps=rate,kind=kind,number=num,group=group,
                                high_real=float(h.real),high_imag=float(h.imag),
                                low_real=float(l.real),low_imag=float(l.imag),
                                contrast_amplitude=float(abs(h-l)),
                                contrast_phase_rad=float(np.angle(h*np.conj(l))),
                                pilot_correlation=float(meta["pilot_correlations"][group]),
                                pilot_offset_samples=float(meta["pilot_offsets_samples"][group])))
        # Calibration noise: remove the deterministic level mean and phase ramp.
        rphase=[];ramp=[]
        for k in range(9):
            a=hdr+(13+k)*chip*spp;b=hdr+(14+k)*chip*spp
            z=mean_window(x,a,b,freq)
            ph=np.unwrap(np.angle(z));t=np.arange(len(z))
            ph=ph-np.polyval(np.polyfit(t,ph,1),t)
            rphase.append(ph);ramp.append(abs(z)-abs(z).mean())
        cp=np.concatenate(rphase);ca=np.concatenate(ramp)
        noise.append(dict(rate_ksps=rate,kind=kind,number=num,source="calibration_plateaus",
                          n_samples=len(cp),amplitude_residual_sd=float(ca.std()),
                          phase_residual_sd_rad=float(cp.std()),
                          amplitude_phase_corr=float(np.corrcoef(ca,cp)[0,1]),
                          phase_increment_sd_rad=float(np.diff(cp).std()),
                          residual_frequency_hz=delta,
                          amplitude_acf_lag1=correlation_time(ca,[1])[0],
                          phase_acf_lag1=correlation_time(cp,[1])[0]))
        # Long constant gray source: measure noise after deterministic phase trend.
        if kind=="pattern" and num==1:
            # Middle of one 20-row group: avoid its guard and Barker marker.
            centerbyte=int(byte[110,160]);mid=int(round(hdr+centerbyte*spp))
            idx=np.arange(mid-20000,mid+20000,5,dtype=np.int64)
            z=baseband(x,idx,freq)
            a=np.abs(z);ph=np.unwrap(np.angle(z));t=np.arange(len(z))/(FS/5)
            fit=np.polyfit(t,ph,1);pr=ph-np.polyval(fit,t);ar=a-a.mean()
            sr=FS/5
            nrow=dict(rate_ksps=rate,kind=kind,number=num,source="flat_pattern_payload",
                      n_samples=len(z),amplitude_residual_sd=float(ar.std()),
                      phase_residual_sd_rad=float(pr.std()),
                      amplitude_phase_corr=float(np.corrcoef(ar,pr)[0,1]),
                      phase_increment_sd_rad=float(np.diff(pr).std()),
                      residual_frequency_hz=float(fit[0]/(2*np.pi)),
                      amplitude_acf_lag1=correlation_time(ar,[1])[0],
                      phase_acf_lag1=correlation_time(pr,[1])[0])
            for ms in (.25,.5,1,2):
                nrow[f"allan_phase_rate_{ms:g}ms_rad_s"]=allan_phase_rate(pr,1/sr,int(sr*ms/1000))
            noise.append(nrow)
            phase_hist,phase_edges=np.histogram(pr,bins=100)
            increment_hist,increment_edges=np.histogram(np.diff(pr),bins=100)
            amplitude_hist,amplitude_edges=np.histogram(ar,bins=100)
            np.savez_compressed(DEST/f"noise_spectrum_{rate}ksps.npz",
                                frequency_hz=np.fft.rfftfreq(4096,1/sr),
                                amplitude_psd=simple_psd(ar,sr),phase_psd=simple_psd(pr,sr),
                                amplitude_acf=np.asarray(correlation_time(ar,range(1,257))),
                                phase_acf=np.asarray(correlation_time(pr,range(1,257))),
                                phase_residual_hist=phase_hist,
                                phase_residual_edges=phase_edges,
                                phase_increment_hist=increment_hist,
                                phase_increment_edges=increment_edges,
                                amplitude_residual_hist=amplitude_hist,
                                amplitude_residual_edges=amplitude_edges)
            traces.append((rate,kind,num,idx[:2048]/FS,z[:2048]))
        if kind=="pattern" and num in (3,4,5):
            rel=PATTERNS[num-1];gt=load_gray(DATA/"test_patterns_320x240"/rel).astype(np.uint8)
            zz=pixel_complex(x,byte,hdr,spp,freq)
            for rising in (0,1):
                ev=[a for a in step_events(gt,zz) if a[0]==rising]
                if not ev:continue
                stack=np.asarray([v[1] for v in ev]);curve=np.nanmean(stack,axis=0)
                ampcurve=np.nanmean(np.asarray([v[2] for v in ev]),axis=0)
                phcurve=np.nanmean(np.asarray([v[3] for v in ev]),axis=0)
                row=dict(rate_ksps=rate,kind=kind,number=num,
                         pattern=rel,direction="rise" if rising else "fall",
                         n_edges=len(ev),source_span_mean=float(np.mean([v[4] for v in ev])),
                         **step_metrics(curve))
                row.update({f"complex_step_{k-8}":float(curve[k]) for k in range(17)})
                row.update({f"amplitude_step_{k-8}":float(ampcurve[k]) for k in range(17)})
                row.update({f"phase_step_{k-8}":float(phcurve[k]) for k in range(17)})
                steps.append(row)
        if kind=="pattern" and num==5:
            idx=np.arange(hdr+int(.02*FS),hdr+int(.025*FS),5)
            z=baseband(x,idx,freq);traces.append((rate,kind,num,idx[:2048]/FS,z[:2048]))
        print(f"{j+1}/75 {rate} {kind} {num}",flush=True)
    for name,rows in (("iq_amplitude_phase_metrics.csv",captures),
                      ("iq_gray_response.csv",levels),
                      ("iq_marker_response.csv",markers),
                      ("iq_noise_statistics.csv",noise),
                      ("iq_step_response_metrics.csv",steps)):
        pd.DataFrame(rows).to_csv(DEST/name,index=False)
    for rate,kind,num,t,z in traces:
        np.savez_compressed(DEST/f"iq_trace_{rate}_{kind}_{num:04d}.npz",
                            time_s=t,amplitude=np.abs(z),phase_rad=np.unwrap(np.angle(z)),
                            complex_samples=z)
    print(DEST)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
