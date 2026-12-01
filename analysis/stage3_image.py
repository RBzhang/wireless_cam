"""Stream saved REDS BMP/GT/JSON into Stage-3 distortion sufficient statistics.

No source files are written. --smoke processes two scenes and writes only to
analysis/results/stage3_smoke; the full run writes stage3/. Expensive spatial
FFT and lag diagnostics use one frame per scene and every 25th frame,
respectively; pixel/gray/transition/group/JSON statistics use every frame.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, RATES, load_gray

H,W=240,320
NPIX=H*W
GRAY=np.arange(256,dtype=np.float64)
ERROR=np.arange(-255,256,dtype=np.float64)
LAGS=np.arange(1,65)


def hist_stats(counts,axis):
    n=counts.sum()
    if n==0:return [np.nan]*10
    p=counts/n; mean=float(p@axis); z=axis-mean
    var=float(p@(z*z)); sd=var**.5
    c=np.cumsum(counts)
    q=lambda a:float(axis[np.searchsorted(c,a*n,side="left")])
    return [int(n),mean,var,float(p@(z**3)/sd**3) if sd else np.nan,
            float(p@(z**4)/var**2-3) if var else np.nan,
            q(.01),q(.05),q(.5),q(.95),q(.99)]


def run(smoke=False):
    dest=OUT/("stage3_smoke" if smoke else "stage3")
    dest.mkdir(parents=True,exist_ok=True)
    # Fixed global GT-complexity quintiles from the established Stage-1 table.
    old=pd.read_csv(OUT/"image_metrics.csv",usecols=["rate_ksps","scene","frame",
                                                       "serpentine_difference_energy"])
    qvals=old[old.rate_ksps==100].serpentine_difference_energy.quantile([.2,.4,.6,.8]).to_numpy()
    del old
    pixel=[]; cond=[]; trans=[]; lagrows=[]; temporal=[]; groups=[]; edge_rows=[]
    cal_file=(dest/"calibration_statistics.csv").open("w",newline="")
    cal_writer=None
    all_hist=[];all_joint=[];all_texture=[];acf_stack=[];psd_stack=[]
    for rate in RATES:
        eh=np.zeros(511,dtype=np.int64);joint=np.zeros((256,256),dtype=np.int64)
        tex=np.zeros((5,511),dtype=np.int64)
        th=np.zeros(511,dtype=np.int64);ts=np.zeros(511);ts2=np.zeros(511)
        row_sum=np.zeros(H);row_count=np.zeros(H,dtype=np.int64)
        col_sum=np.zeros(W);col_count=np.zeros(W,dtype=np.int64)
        group_sum=np.zeros((12,6400));group_count=np.zeros((12,6400),dtype=np.int64)
        group_mse=np.zeros(12);group_n=np.zeros(12,dtype=np.int64)
        group_corr=np.zeros((12,3));group_off=np.zeros((12,3));group_err=np.zeros((12,3))
        edge_sum=np.zeros((2,2,2,17));edge_n=np.zeros((2,2,2),dtype=np.int64)
        lag_sum=np.zeros((64,7));lag_n=np.zeros(64,dtype=np.int64)
        acf_sum=np.zeros((65,65));psd_sum=np.zeros((H,W));acf_n=0
        frame_count=0;rx_zero=rx_full=0
        for si in range(2 if smoke else 270):
            scene=f"{si:03d}";prev_curve=None;seq=[]
            for frame in range(100):
                stem=f"{frame:08d}"
                gt=load_gray(DATA/"GT_320x240"/scene/f"{stem}.png").astype(np.uint8)
                root=DATA/"receive_REDS"/f"{rate}KSPS"/scene
                rx=load_gray(root/f"{stem}.bmp").astype(np.uint8)
                meta=json.loads((root/f"{stem}.json").read_text())
                if meta["pixel_rate_hz"]!=rate*1000 or meta["scan_order"]!="serpentine":
                    raise ValueError((rate,scene,frame,"metadata mismatch"))
                g=gt.astype(np.int16);r=rx.astype(np.int16);e=r-g
                snake_g=g.copy();snake_r=r.copy();snake_e=e.copy()
                snake_g[1::2]=snake_g[1::2,::-1]
                snake_r[1::2]=snake_r[1::2,::-1]
                snake_e[1::2]=snake_e[1::2,::-1]
                scan=snake_g.ravel();serr=snake_e.ravel()
                d=np.diff(snake_g,axis=1).ravel()
                complexity=float(np.mean(np.diff(scan).astype(np.float64)**2))
                qi=int(np.searchsorted(qvals,complexity))
                h=np.bincount((e.ravel()+255).astype(np.int32),minlength=511)
                eh+=h
                joint+=np.bincount((g.ravel().astype(np.int32)*256+r.ravel()),
                                   minlength=65536).reshape(256,256)
                tex[qi]+=np.bincount((e.ravel()+255).astype(np.int32),minlength=511)
                err_at_transition=snake_e[:,1:].ravel().astype(np.float64)
                idx=(d+255).astype(np.int32)
                th+=np.bincount(idx,minlength=511)
                ts+=np.bincount(idx,weights=err_at_transition,minlength=511)
                ts2+=np.bincount(idx,weights=err_at_transition**2,minlength=511)
                row_sum+=e.mean(1);row_count+=1
                col_sum+=e.mean(0);col_count+=1
                # Group positions follow the transmitted snake order. Group
                # MSE is unchanged by this permutation, but first/last and
                # within-row statistics require it.
                gg=snake_e.reshape(12,6400)
                group_sum+=gg;group_count+=1
                group_mse+=np.mean(gg.astype(np.float64)**2,axis=1)
                group_n+=1
                pcor=np.asarray(meta["pilot_correlations"],dtype=float)
                poff=np.asarray(meta["pilot_offsets_samples"],dtype=float)
                gmse=np.mean(gg.astype(np.float64)**2,axis=1)
                for target,v in ((group_corr,pcor),(group_off,poff),(group_err,gmse)):
                    target[:,0]+=v;target[:,1]+=v*v
                group_corr[:,2]+=pcor*gmse;group_off[:,2]+=poff*gmse
                curve=np.asarray(meta["calibration_phase_radians"],dtype=float)
                if curve.shape!=(9,):raise ValueError("calibration length")
                levels=np.array([0,32,64,96,128,160,192,224,255])
                fit=np.polyfit(levels,curve,1);res=curve-np.polyval(fit,levels)
                row=dict(rate_ksps=rate,scene=scene,frame=frame,
                         mean_error=float(e.mean()),rmse=float(np.sqrt(np.mean(e.astype(float)**2))),
                         texture_quintile=qi+1,cal_span=float(curve[-1]-curve[0]),
                         cal_slope=float(fit[0]),cal_linear_rmse=float(np.sqrt(np.mean(res**2))),
                         # Raw absolute phase change includes an arbitrary
                         # frame reference. Use the anchored shape-change
                         # table from stage3_summarize_plot for interpretation.
                         cal_change_rms=(float(np.sqrt(np.mean((curve-prev_curve)**2)))
                                         if prev_curve is not None else np.nan),
                         pilot_corr_mean=float(pcor.mean()),pilot_corr_min=float(pcor.min()),
                         pilot_corr_std=float(pcor.std()),pilot_offset_rms=float(np.sqrt(np.mean(poff**2))),
                         relative_sample_clock_error=(float(meta["last_samples_per_pixel"])/5-1),
                         frequency_offset_hz=float(meta["frequency_offset_hz"]),
                         frequency_fit_residual_radians=float(meta["frequency_fit_residual_radians"]),
                         phase_step_count=len(meta["corrected_phase_step_samples"]))
                row.update({f"phase_level_{j}":float(v) for j,v in enumerate(curve)})
                row.update({f"phase_sensitivity_{j}":float(v) for j,v in enumerate(np.diff(curve)/np.diff(levels))})
                row.update({f"pilot_corr_{j}":float(v) for j,v in enumerate(pcor)})
                row.update({f"pilot_offset_{j}":float(v) for j,v in enumerate(poff)})
                if cal_writer is None:
                    cal_writer=csv.DictWriter(cal_file,fieldnames=list(row));cal_writer.writeheader()
                cal_writer.writerow(row);prev_curve=curve
                # Temporal diagnostics use a fixed 1-in-8 spatial grid, within scene only.
                seq.append(e[::8,::8].astype(np.float32).ravel())
                # One independent frame per scene for 2D error ACF/PSD.
                if frame==0:
                    z=e.astype(np.float64)-e.mean()
                    f=np.fft.fft2(z,s=(2*H,2*W));a=np.fft.ifft2(abs(f)**2).real
                    a=np.fft.fftshift(a)
                    denom=(H-np.abs(np.arange(-32,33)))[:,None]*(W-np.abs(np.arange(-32,33)))[None,:]
                    acf_sum+=a[H-32:H+33,W-32:W+33]/denom
                    psd_sum+=np.fft.fftshift(abs(np.fft.fft2(z))**2)/NPIX
                    acf_n+=1
                # Stratified frames for all 64 scan lags; exclude row boundaries.
                if frame%25==0:
                    pos=np.arange(64,NPIX,32,dtype=np.int32)
                    pos=pos[(pos%W)>=64]
                    ex=serr[pos].astype(np.float64)
                    for j,lag in enumerate(LAGS):
                        xin=scan[pos-lag].astype(float)
                        yout=snake_r.ravel()[pos].astype(float)
                        lag_sum[j]+=[len(pos),ex.sum(),xin.sum(),(ex*xin).sum(),
                                     (xin*xin).sum(),yout.sum(),(yout*xin).sum()]
                        lag_n[j]+=len(pos)
                # Natural-image edge responses: up to 32 well-separated edges/frame.
                if frame%10==0:
                    dd=np.diff(scan.astype(np.float32))
                    cand=np.flatnonzero(np.abs(dd)>=64)+1
                    cand=cand[(cand%W>=9)&(cand%W<W-9)][::max(1,len(cand)//32)][:32]
                    for pos in cand:
                        pre=scan[pos-5:pos].astype(float);post=scan[pos:pos+5].astype(float)
                        if abs(post.mean()-pre.mean())<48:continue
                        sign=int(post.mean()<pre.mean());amp=int(abs(post.mean()-pre.mean())>=128)
                        rough=int(max(pre.std(),post.std())>=20)
                        norm=(snake_r.ravel()[pos-8:pos+9]-pre.mean())/(post.mean()-pre.mean())
                        edge_sum[sign,amp,rough]+=norm;edge_n[sign,amp,rough]+=1
                zc=int(np.count_nonzero(rx==0));fc=int(np.count_nonzero(rx==255))
                frame_count+=1;rx_zero+=zc;rx_full+=fc
            seq=np.asarray(seq,dtype=np.float64)
            for lag in range(1,17):
                a=seq[lag:].ravel().copy();b=seq[:-lag].ravel().copy()
                a-=a.mean();b-=b.mean()
                temporal.append(dict(rate_ksps=rate,scene=scene,lag_frames=lag,
                                     correlation=float(np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b))),
                                     pixels_per_frame=seq.shape[1]))
            if (si+1)%30==0 or smoke:print(f"{rate} kSPS scenes {si+1}/{2 if smoke else 270}",flush=True)
        all_hist.append(eh);all_joint.append(joint);all_texture.append(tex)
        acf_stack.append(acf_sum/acf_n);psd_stack.append(psd_sum/acf_n)
        fields=["n_pixels","mean","variance","skewness","excess_kurtosis",
                "p1","p5","p50","p95","p99"]
        pixel.append(dict(rate_ksps=rate,**dict(zip(fields,hist_stats(eh,ERROR))),
                          positive_fraction=float(eh[256:].sum()/eh.sum()),
                          negative_fraction=float(eh[:255].sum()/eh.sum()),
                          rx_zero_fraction=rx_zero/(frame_count*NPIX),
                          rx_255_fraction=rx_full/(frame_count*NPIX)))
        for gray in range(256):
            h=joint[gray];ce=np.zeros(511,dtype=np.int64);ce[255-gray:511-gray]=h
            st=hist_stats(ce,ERROR)
            cond.append(dict(rate_ksps=rate,gt_gray=gray,
                             **dict(zip(fields,st)),rx_mean=st[1]+gray))
        for qi in range(5):
            pixel.append(dict(rate_ksps=rate,texture_quintile=qi+1,
                              **dict(zip(fields,hist_stats(tex[qi],ERROR)))))
        for signed in range(-255,256):
            k=signed+255
            trans.append(dict(rate_ksps=rate,signed_transition=signed,
                              count=int(th[k]),mean_error=ts[k]/th[k] if th[k] else np.nan,
                              error_variance=ts2[k]/th[k]-(ts[k]/th[k])**2 if th[k] else np.nan))
        for j,lag in enumerate(LAGS):
            n,s_e,s_x,s_ex,s_xx,s_y,s_yx=lag_sum[j]
            lagrows.append(dict(rate_ksps=rate,lag_pixels=lag,n=int(n),
                                error_prev_input_cov=s_ex/n-s_e*s_x/n**2,
                                input_output_cross_cov=s_yx/n-s_y*s_x/n**2,
                                prev_input_variance=s_xx/n-(s_x/n)**2))
        n=group_n[0]
        for j in range(12):
            c=group_corr[j];o=group_off[j];m=group_err[j]
            def cc(z):
                cov=z[2]/n-z[0]*m[0]/n**2
                va=z[1]/n-(z[0]/n)**2
                vm=m[1]/n-(m[0]/n)**2
                return cov/np.sqrt(va*vm) if va>0 and vm>0 else np.nan
            groups.append(dict(rate_ksps=rate,group=j,mean_mse=group_mse[j]/n,
                               mean_pilot_corr=c[0]/n,mean_pilot_offset=o[0]/n,
                               corr_pilot_vs_group_mse=cc(c),
                               corr_offset_vs_group_mse=cc(o),
                               first_pixel_mean_error=group_sum[j,0]/n,
                               last_pixel_mean_error=group_sum[j,-1]/n))
        for sign in range(2):
            for amp in range(2):
                for rough in range(2):
                    for offset in range(-8,9):
                        cnt=edge_n[sign,amp,rough]
                        edge_rows.append(dict(rate_ksps=rate,direction="fall" if sign else "rise",
                                              gray_span="128+" if amp else "48-127",
                                              texture="rough" if rough else "smooth",offset_pixels=offset,
                                              count=int(cnt),mean_normalized_rx=edge_sum[sign,amp,rough,offset+8]/cnt if cnt else np.nan))
        np.savez_compressed(dest/f"rate_{rate}_spatial_and_position.npz",
                            acf=acf_sum/acf_n,psd=psd_sum/acf_n,
                            row_mean_error=row_sum/row_count,column_mean_error=col_sum/col_count,
                            group_position_mean_error=group_sum/group_count,
                            error_histogram=eh,texture_error_histogram=tex,
                            conditional_gray_counts=joint,
                            signed_transition_count=th)
    def save(rows,name):pd.DataFrame(rows).to_csv(dest/name,index=False)
    save(pixel,"pixel_error_statistics.csv");save(cond,"conditional_gray_statistics.csv")
    save(trans,"scan_order_isi_statistics.csv");save(lagrows,"scan_lag_cross_statistics.csv")
    save(temporal,"temporal_error_correlation.csv");save(groups,"frame_group_statistics.csv")
    cal_file.close();save(edge_rows,"natural_edge_response.csv")
    np.savez_compressed(dest/"conditional_gray_probability.npz",
                        rate_ksps=np.asarray(RATES),counts=np.asarray(all_joint),
                        probabilities=np.asarray(all_joint)/np.maximum(np.asarray(all_joint).sum(2,keepdims=True),1))
    np.savez_compressed(dest/"spatial_error_correlation.npz",rate_ksps=np.asarray(RATES),
                        acf=np.asarray(acf_stack),psd=np.asarray(psd_stack))
    pd.DataFrame([dict(rate_ksps=r,complexity_quintile_boundary=q) for r,q in zip((1,2,3,4),qvals)]).to_csv(dest/"complexity_boundaries.csv",index=False)
    print(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true")
    run(p.parse_args().smoke)
