"""Capture/scene uncertainty tables and English Stage-4 publication figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_data_analysis import OUT,RATES
from iq_spectrum import FS

DEST=OUT/"stage4";FIG=DEST/"figures"
RNG=np.random.default_rng(20261204)
COLORS=plt.cm.viridis(np.linspace(.08,.9,5))


def ci(values,nboot=1000):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if len(a)==0:return np.nan,np.nan,np.nan
    if len(a)==1:return float(a[0]),np.nan,np.nan
    b=a[RNG.integers(0,len(a),(nboot,len(a)))].mean(1)
    return float(a.mean()),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))


def save(name):
    FIG.mkdir(exist_ok=True)
    plt.tight_layout()
    for ext in ("pdf","svg","png"):
        plt.savefig(FIG/f"{name}.{ext}",dpi=220,bbox_inches="tight")
    plt.close()


def summaries():
    d=pd.read_csv(DEST/"ddc_verification.csv")
    m=pd.read_csv(DEST/"marker_timing.csv")
    t=pd.read_csv(DEST/"segment_timing.csv")
    timing=t.groupby(["rate_ksps","kind","number"]).agg(
      median_segment_clock_ppm=("clock_offset_ppm","median"),
      segment_clock_ppm_sd=("clock_offset_ppm","std"),
      n_segments=("endpoint_measured","sum")).reset_index()
    timing=timing.merge(d,on=["rate_ksps","kind","number"])
    timing.to_csv(DEST/"timing_capture_summary.csv",index=False)
    rows=[]
    for (rate,kind),g in timing.groupby(["rate_ksps","kind"]):
        for metric in ("refined_if_hz","padding_residual_hz","calibration_residual_hz",
                       "barker_residual_hz","max_single_mapping_error_samples",
                       "median_segment_clock_ppm","segment_clock_ppm_sd",
                       "marker_peak_width_median_samples"):
            mean,lo,hi=ci(g[metric])
            rows.append(dict(rate_ksps=rate,kind=kind,metric=metric,n_captures=len(g),
                             mean=mean,median=g[metric].median(),ci95_low=lo,ci95_high=hi,
                             minimum=g[metric].min(),maximum=g[metric].max()))
    pd.DataFrame(rows).to_csv(DEST/"timing_capture_bootstrap.csv",index=False)
    st=pd.read_csv(DEST/"sample_step_by_capture.csv")
    rows=[]
    for keys,g in st.groupby(["rate_ksps","direction","component"]):
        for metric in ("rise_10_90_us","delay_50_us","settling_us","overshoot",
                       "undershoot","plateau_contrast_t"):
            values=g[metric].replace([np.inf,-np.inf],np.nan)
            if not values.notna().any():continue
            mean,lo,hi=ci(values)
            rows.append(dict(rate_ksps=keys[0],direction=keys[1],component=keys[2],
                             metric=metric,n_captures=values.notna().sum(),
                             mean=mean,median=values.median(),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(rows).to_csv(DEST/"sample_step_capture_bootstrap.csv",index=False)
    asym=[]
    complex_steps=st[st.component=="complex"]
    for rate,g in complex_steps.groupby("rate_ksps"):
        wide=g.pivot(index=["kind","number"],columns="direction",
                     values=["rise_10_90_us","delay_50_us"])
        for metric in ("rise_10_90_us","delay_50_us"):
            delta=(wide[(metric,"fall")]-wide[(metric,"rise")]).dropna()
            mean,lo,hi=ci(delta)
            asym.append(dict(rate_ksps=rate,metric=f"fall_minus_rise_{metric}",
                 n_captures=len(delta),mean=mean,ci95_low=lo,ci95_high=hi))
    pd.DataFrame(asym).to_csv(DEST/"sample_step_asymmetry_paired_capture.csv",index=False)
    # Independent IQ captures, not Barker events, form uncertainty units.
    raw=pd.read_csv(DEST/"sample_step_curves.csv")
    curves=[]
    for keys,g in raw.groupby(["rate_ksps","direction","component"]):
        pivot=g.pivot_table(index=["kind","number"],columns="time_us",
                            values="normalized_response")
        a=pivot.to_numpy();n=len(a)
        if n==0:continue
        draw=RNG.integers(0,n,(400,n))
        b=a[draw].mean(axis=1)
        low=np.percentile(b,2.5,axis=0);high=np.percentile(b,97.5,axis=0)
        for k,time in enumerate(pivot.columns):
            curves.append(dict(rate_ksps=keys[0],direction=keys[1],component=keys[2],
                 time_us=float(time),n_captures=n,mean=float(a[:,k].mean()),
                 ci95_low=float(low[k]),ci95_high=float(high[k])))
    pd.DataFrame(curves).to_csv(DEST/"sample_step_curve_capture_bootstrap.csv",index=False)
    bmp=pd.read_csv(DEST/"bmp_fir_boundary_validation.csv",dtype={"scene":str})
    rows=[]
    for (rate,split,model),g in bmp.groupby(["rate_ksps","split","model"]):
        s=g.groupby("scene").mean(numeric_only=True)
        for metric in ("rmse_gray","low_frequency_rmse_gray","high_frequency_rmse_gray"):
            mean,lo,hi=ci(s[metric])
            rows.append(dict(rate_ksps=rate,split=split,model=model,metric=metric,
                             n_scenes=len(s),mean=mean,ci95_low=lo,ci95_high=hi))
    pd.DataFrame(rows).to_csv(DEST/"bmp_fir_boundary_scene_bootstrap.csv",index=False)
    paired=[]
    for (rate,split),g in bmp.groupby(["rate_ksps","split"]):
        wide=g.groupby(["scene","model"]).rmse_gray.mean().unstack()
        diff=wide.group_continuous-wide.row_reset
        mean,lo,hi=ci(diff)
        paired.append(dict(rate_ksps=rate,split=split,n_scenes=len(diff),
                           group_minus_row_rmse_gray=mean,ci95_low=lo,ci95_high=hi))
    pd.DataFrame(paired).to_csv(DEST/"bmp_boundary_paired_scene_bootstrap.csv",index=False)
    ef=pd.read_csv(DEST/"edge_model_validation_by_unit.csv",dtype={"unit":str})
    unit=ef.groupby(["rate_ksps","split","unit","model"]).apply(
        lambda z:pd.Series(dict(n_edges=int(z.n_edges.sum()),
          mean_edge_mse_gray=float(np.average(z.mean_edge_mse_gray,weights=z.n_edges)))),
        include_groups=False).reset_index()
    unit.to_csv(DEST/"edge_model_validation_by_scene.csv",index=False)
    rows=[]
    for keys,g in unit.groupby(["rate_ksps","split","model"]):
        mean,lo,hi=ci(g.mean_edge_mse_gray)
        rows.append(dict(rate_ksps=keys[0],split=keys[1],model=keys[2],
                         n_units=len(g),mean_mse_gray=mean,ci95_low=lo,ci95_high=hi))
    pd.DataFrame(rows).to_csv(DEST/"edge_model_scene_bootstrap.csv",index=False)
    paired=[]
    for (rate,split),g in unit.groupby(["rate_ksps","split"]):
        wide=g.pivot(index="unit",columns="model",values="mean_edge_mse_gray")
        if not {"symmetric","directional"}.issubset(wide):continue
        mean,lo,hi=ci(wide.directional-wide.symmetric)
        paired.append(dict(rate_ksps=rate,split=split,n_units=len(wide),
                           directional_minus_symmetric_mse_gray=mean,
                           ci95_low=lo,ci95_high=hi))
    pd.DataFrame(paired).to_csv(DEST/"edge_direction_paired_unit_bootstrap.csv",index=False)
    feat=pd.read_csv(DEST/"fir_residual_features_by_scene.csv",dtype={"scene":str,"category":str})
    rows=[]
    for keys,g in feat[feat.split=="test"].groupby(["rate_ksps","model","feature","category"]):
        a=g.groupby("scene").mean(numeric_only=True)
        for metric in ("mae_gray","mse_gray","mean_residual_gray"):
            mean,lo,hi=ci(a[metric])
            rows.append(dict(rate_ksps=keys[0],model=keys[1],feature=keys[2],
                category=keys[3],metric=metric,n_scenes=len(a),mean=mean,
                ci95_low=lo,ci95_high=hi))
    pd.DataFrame(rows).to_csv(DEST/"fir_residual_feature_scene_bootstrap.csv",index=False)
    assoc=[]
    for (rate,model),g in bmp[bmp.split=="test"].groupby(["rate_ksps","model"]):
        for field in ("pilot_corr_min","pilot_offset_rms","cal_span_rad",
                      "cal_linearity_rmse_rad","frequency_offset_hz","relative_clock_error"):
            x=g[field];y=g.rmse_gray
            xc=x-g.groupby("scene")[field].transform("mean")
            yc=y-g.groupby("scene").rmse_gray.transform("mean")
            assoc.append(dict(rate_ksps=rate,model=model,field=field,
                              n_scenes=g.scene.nunique(),pearson_all=x.corr(y),
                              pearson_within_scene=xc.corr(yc)))
    pd.DataFrame(assoc).to_csv(DEST/"fir_residual_calibration_associations.csv",index=False)
    iq=pd.read_csv(DEST/"iq_selected_residual_timing.csv")
    pd.DataFrame([dict(rate_ksps=rate,n_captures=len(g),
         pearson_max_mapping_error_vs_fir_rmse=g.marker_mapping_max_error_samples.corr(
             g.fir_residual_rmse_gray)) for rate,g in iq.groupby("rate_ksps")]).to_csv(
                 DEST/"fir_residual_timing_association.csv",index=False)
    spectrum=np.load(DEST/"flat_noise_psd.npz")
    freq=spectrum["frequency_hz"];spurs=[]
    for rate in RATES:
        phase=spectrum["phase_psd"][spectrum["rate_ksps"]==rate].mean(axis=0)
        valid=(freq>1000)&(freq<500000)
        peak_idx=int(np.argmax(np.where(valid,phase,0)))
        peak=float(freq[peak_idx])
        background=float(np.median(phase[valid&(abs(freq-peak)>10000)]))
        band=valid&(abs(freq-peak)<3000)
        spurs.append(dict(rate_ksps=rate,peak_baseband_hz=peak,
             peak_over_background_db=float(10*np.log10(phase[peak_idx]/background)),
             local_6khz_power_fraction=float(phase[band].sum()/phase[valid].sum()),
             n_groups=12,independent_captures=1))
    pd.DataFrame(spurs).to_csv(DEST/"flat_noise_dominant_spurs.csv",index=False)
    return d,m,t,st,bmp,unit,feat


def plots(d,m,t,st,bmp,unit,feat):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    # 1. IF vs baseband PSD for REDS and pattern captures at 200 kSPS.
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for panel,kind in enumerate(("reds","pattern")):
        z=np.load(DEST/f"ddc_psd_200_{kind}_1.npz")
        f=z["frequency_hz"]/1000
        for name,label,color in (("raw_psd","Raw IF IQ","#a34a28"),
                                 ("baseband_psd","After per-file DDC","#176785")):
            p=z[name];ax[panel].plot(f,10*np.log10(p+1e-20),color=color,label=label)
        ax[panel].set(xlim=(-30,130),xlabel="Frequency on raw / DDC axes, respectively (kHz)",
                      ylabel="PSD (dB/Hz, arbitrary IQ units)",
                      title=f"200 kSPS {kind.upper()}")
    ax[0].legend(fontsize=7);save("01_raw_if_and_baseband_psd")
    # 2. Complex trajectory and unwrapped phase before/after DDC.
    z=np.load(DEST/"iq_trace_200_reds_1.npz")
    time_ms=(z["time_s"]-z["time_s"][0])*1e3
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    k=time_ms<=.7
    ax[0].plot(z["raw_i"][k],z["raw_q"][k],lw=.5,label="Raw IF IQ")
    ax[0].plot(z["baseband_i"][k],z["baseband_q"][k],lw=.5,label="After DDC")
    ax[0].set(xlabel="I (USRP units)",ylabel="Q (USRP units)",title="IQ trajectory")
    ax[0].legend(fontsize=7)
    reconstructed=z["baseband_phase_rad"]+z["if_rotation_phase_rad"]
    ax[1].plot(time_ms[k],reconstructed[k]-reconstructed[0],
               label="Baseband phase + estimated IF rotation")
    ax[1].plot(time_ms[k],z["baseband_phase_rad"][k]-z["baseband_phase_rad"][0],label="Baseband phase")
    ax[1].set(xlabel="Time (ms)",ylabel="Unwrapped phase change (rad)")
    ax[1].legend(fontsize=7);save("02_ddc_iq_trajectory_and_phase")
    # 3. Difference between one-scale and Barker-piecewise timing.
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for rate,color in zip(RATES,COLORS):
        g=m[m.rate_ksps==rate]
        q=g.groupby("group").one_scale_error_samples.median()
        ax[0].plot(q.index+1,q.values/FS*1e6,marker="o",ms=3,color=color,label=f"{rate} kSPS")
        k=t[t.rate_ksps==rate]
        ax[1].plot(np.arange(12)+1,k.groupby("segment").clock_offset_ppm.median(),
                   marker="o",ms=3,color=color)
    ax[0].set(xlabel="Barker-7 group",ylabel="Marker error: single time scale (us)")
    ax[1].set(xlabel="Protocol segment",ylabel="Measured sample-ratio offset (ppm)")
    ax[0].legend(fontsize=7,ncol=2);save("03_piecewise_barker_timing")
    # 4. 5-MSPS complex step response, capture bootstrap.
    sc=pd.read_csv(DEST/"sample_step_curve_capture_bootstrap.csv")
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4),sharey=True)
    for panel,rate in enumerate((100,500)):
        for direction,color in (("rise","#176785"),("fall","#a34a28")):
            g=sc[(sc.rate_ksps==rate)&(sc.component=="complex")&(sc.direction==direction)]
            ax[panel].plot(g.time_us,g["mean"],label=direction.capitalize(),color=color)
            ax[panel].fill_between(g.time_us,g.ci95_low,g.ci95_high,color=color,alpha=.16)
        ax[panel].axvline(0,color="gray",lw=.6)
        ax[panel].set(xlim=(-100,100),xlabel="Time from Barker edge (us)",title=f"{rate} kSPS")
    ax[0].set(ylabel="Normalized complex projection");ax[0].legend(fontsize=7)
    save("04_sample_level_barker_step_response")
    # 5. Full-rate flat-pattern residuals; 12 groups are one capture/rate.
    n=pd.read_csv(DEST/"flat_noise_groups.csv")
    z=np.load(DEST/"flat_noise_psd.npz")
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for rate,color in zip(RATES,COLORS):
        g=n[n.rate_ksps==rate]
        ax[0].scatter(np.full(len(g),rate),g.phase_residual_sd_rad,color=color,s=10)
        ax[0].plot([rate],[g.phase_residual_sd_rad.median()],marker="_",ms=15,color="black")
        pp=z["phase_psd"][z["rate_ksps"]==rate].mean(axis=0)
        f=z["frequency_hz"]
        mask=(f>200)&(f<400000)
        ax[1].plot(f[mask]/1000,10*np.log10(pp[mask]+1e-20),color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Pixel rate (kSPS)",ylabel="Detrended phase residual SD (rad)")
    ax[1].set(xlabel="Baseband frequency (kHz)",ylabel="Phase residual PSD (dB rad²/Hz)",xscale="log")
    ax[1].legend(fontsize=7);save("05_full_rate_flat_gray_phase_residual")
    # 6. Shared continuous-time magnitude and discrete-time BMP steps.
    c=pd.read_csv(DEST/"continuous_frequency_response.csv")
    h=pd.read_csv(DEST/"bmp_fir_physical_time.csv")
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for rate,color in zip(RATES,COLORS):
        g=c[(c.rate_ksps==rate)&(c.model=="free_fir")]
        ax[0].plot(g.frequency_hz/1000,g.gain_db,color=color,label=f"{rate} kSPS")
        q=h[h.rate_ksps==rate]
        ax[1].plot(q.time_us,q.normalized_step,marker=".",ms=3,color=color)
    g=c[(c.rate_ksps==100)&(c.model=="first_order")]
    ax[0].plot(g.frequency_hz/1000,g.gain_db,color="black",ls="--",label="Shared first-order fit")
    ax[0].set(xlabel="Physical frequency (kHz)",ylabel="Relative gain (dB)",title="Saved-BMP equivalent FIR")
    ax[1].set(xlim=(0,120),xlabel="Physical lag (us)",ylabel="Normalized cumulative FIR step")
    ax[0].legend(fontsize=7,ncol=2);save("06_equivalent_bmp_continuous_time_response")
    # 7. Independent-scene residual position features.
    x=pd.read_csv(DEST/"fir_residual_feature_scene_bootstrap.csv")
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for model,style in (("row_reset","--"),("group_continuous","-")):
        for category,color in (("row_first8","#a34a28"),("row_interior","#176785"),
                               ("group_last16","#5e7c25")):
            g=x[(x.model==model)&(x.feature=="position")&(x.category==category)&(x.metric=="mae_gray")]
            ax[0].plot(g.rate_ksps,g["mean"],ls=style,color=color,label=f"{model}: {category}")
    for rate,color in ((100,COLORS[0]),(500,COLORS[-1])):
        g=x[(x.rate_ksps==rate)&(x.model=="group_continuous")&
            (x.feature=="group_index")&(x.metric=="mae_gray")].sort_values("category",key=lambda s:s.astype(int))
        ax[1].plot(g.category.astype(int)+1,g["mean"],marker="o",color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Pixel rate (kSPS)",ylabel="Test residual MAE (gray)")
    ax[1].set(xlabel="Protocol group",ylabel="Test residual MAE (gray)")
    ax[0].legend(fontsize=6,ncol=2);ax[1].legend(fontsize=7);save("07_fir_residual_protocol_structure")
    # 8. Directional edge model vs symmetric, scene-disjoint and pattern test.
    edge=pd.read_csv(DEST/"edge_response_train_curves.csv")
    ev=pd.read_csv(DEST/"edge_model_scene_bootstrap.csv")
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.4))
    for rate,color in ((100,COLORS[0]),(500,COLORS[-1])):
        for direction,style in (("rise","-"),("fall","--")):
            g=edge[(edge.rate_ksps==rate)&(edge.endpoint_pair=="all")&(edge.direction==direction)]
            ax[0].plot(g.offset_pixels,g.normalized_rx_response,color=color,ls=style,
                       marker=".",label=f"{rate} kSPS {direction}")
    for split,axis in (("test",ax[1]),):
        for model,style in (("symmetric","--"),("directional","-")):
            g=ev[(ev.split==split)&(ev.model==model)]
            axis.plot(g.rate_ksps,g.mean_mse_gray,marker="o",ls=style,label=model.capitalize())
    ax[0].set(xlabel="Pixels after isolated GT edge",ylabel="Normalized received edge")
    ax[1].set(xlabel="Pixel rate (kSPS)",ylabel="Held-out edge MSE (gray²)")
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save("08_asymmetric_edge_response_validation")


def run():
    FIG.mkdir(exist_ok=True)
    plots(*summaries())


if __name__=="__main__":run()
