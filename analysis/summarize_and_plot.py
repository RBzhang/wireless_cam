"""Build publication figures and the frame-rate/bandwidth/quality table."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_data_analysis import OUT, RATES
from stage2_baseband_bandwidth import remap_to_baseband,modulation_psd,width

FIG = OUT/"figures"
METRICS = ("psnr","ssim","mae","rmse","mean_intensity_bias",
           "gradient_retention","gradient_error","temporal_difference_error",
           "serpentine_difference_energy","low_frequency_retention",
           "high_frequency_retention","low_frequency_rmse","high_frequency_rmse")


def save(name):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.tight_layout()
    for ext in ("pdf","svg","png"):
        plt.savefig(FIG/f"{name}.{ext}",dpi=240,bbox_inches="tight")
    plt.close()


def bootstrap_by_scene(df, metric, seed=42, nboot=2000):
    rows=[];rng=np.random.default_rng(seed)
    for rate,group in df.groupby("rate_ksps"):
        seq=group.groupby("scene")[metric].mean().to_numpy()
        seq=seq[np.isfinite(seq)]
        draws=rng.integers(0,len(seq),size=(nboot,len(seq)))
        means=seq[draws].mean(1)
        rows.append(dict(rate_ksps=rate,metric=metric,scene_count=len(seq),
                         scene_boot_mean=float(np.mean(seq)),
                         ci95_low=float(np.percentile(means,2.5)),
                         ci95_high=float(np.percentile(means,97.5))))
    return rows


def summarize():
    OUT.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(OUT/"image_metrics.csv")
    iq=pd.read_csv(OUT/"iq_obw.csv")
    patt=pd.read_csv(OUT/"pattern_metrics.csv")
    if len(q)!=135000 or len(iq)!=75 or len(patt)!=25:
        raise ValueError(f"incomplete inputs: {len(q)}, {len(iq)}, {len(patt)}")
    q["complexity_quintile"]=pd.qcut(q["serpentine_difference_energy"],5,
                                      labels=[1,2,3,4,5]).astype(int)
    # All five rates share the same source complexity: quantile membership is
    # therefore identical for paired frames at every rate.
    cols=["rate_ksps","scene","complexity_quintile"]
    stats=[]
    for group_names,group in [("rate",["rate_ksps"]),
                              ("rate_scene",["rate_ksps","scene"]),
                              ("rate_complexity",["rate_ksps","complexity_quintile"])]:
        agg=q.groupby(group)[list(METRICS)].agg(["count","mean","median","std",
                  lambda x:x.quantile(.05),lambda x:x.quantile(.25),
                  lambda x:x.quantile(.75),lambda x:x.quantile(.95)])
        lambda_names={"<lambda_0>":"p5","<lambda_1>":"p25",
                      "<lambda_2>":"p75","<lambda_3>":"p95"}
        agg.columns=[f"{m}_{lambda_names.get(s,s)}" for m,s in agg.columns]
        agg=agg.reset_index();agg.insert(0,"group_type",group_names)
        stats.append(agg)
    pd.concat(stats,ignore_index=True).to_csv(OUT/"image_summary.csv",index=False)
    boots=pd.DataFrame([r for m in METRICS for r in bootstrap_by_scene(q,m)])
    boots.to_csv(OUT/"scene_bootstrap.csv",index=False)
    cboots=[]
    for quintile,g in q.groupby("complexity_quintile"):
        for metric in ("psnr","ssim","low_frequency_rmse","high_frequency_rmse"):
            for row in bootstrap_by_scene(g,metric,seed=100+int(quintile)):
                row["complexity_quintile"]=int(quintile)
                cboots.append(row)
    pd.DataFrame(cboots).to_csv(OUT/"complexity_scene_bootstrap.csv",index=False)
    paired=[];rng=np.random.default_rng(4242)
    for m in ("psnr","ssim","high_frequency_retention","low_frequency_retention",
              "high_frequency_rmse","low_frequency_rmse"):
        wide=q.groupby(["rate_ksps","scene"])[m].mean().unstack(0)
        for rate in RATES[1:]:
            diff=(wide[rate]-wide[100]).dropna().to_numpy()
            draws=rng.integers(0,len(diff),size=(2000,len(diff)))
            dist=diff[draws].mean(1)
            paired.append(dict(metric=m,rate_ksps=rate,reference_rate_ksps=100,
                               mean_scene_paired_difference=float(diff.mean()),
                               ci95_low=float(np.percentile(dist,2.5)),
                               ci95_high=float(np.percentile(dist,97.5)),n_scenes=len(diff)))
    pd.DataFrame(paired).to_csv(OUT/"paired_scene_rate_differences.csv",index=False)
    iq_reds=iq[iq.kind=="reds"]
    iq_reds.groupby("rate_ksps").agg(
        n=("payload_target_obw99_hz","size"),
        payload_target_obw99_median_hz=("payload_target_obw99_hz","median"),
        full_target_obw99_median_hz=("full_target_obw99_hz","median"),
        payload_target_obw95_median_hz=("payload_target_obw95_hz","median"),
        carrier_removed_obw99_median_hz=("payload_carrier_removed_obw99_hz","median"),
        baseband_modulation_obw95_median_hz=("payload_carrier_removed_obw95_hz","median")
    ).to_csv(OUT/"iq_rate_summary.csv")
    table=[]
    for rate in RATES:
        a=q[q.rate_ksps==rate]; b=iq_reds[iq_reds.rate_ksps==rate]
        payload=float(b.payload_duration_s.iloc[0]);content=float(b.content_duration_s.iloc[0]);full=100/rate
        obw=float(b.payload_target_obw99_hz.median())
        modulation_obw=float(b.payload_carrier_removed_obw99_hz.median())
        modulation_obw95=float(b.payload_carrier_removed_obw95_hz.median())
        stage95={}
        for stage in ("content","full"):
            vals=[]
            for rec in b.itertuples():
                z=np.load(OUT/"psd_npz"/f"reds_{rate}_{rec.number:04d}.npz")
                cen=float(z["carrier_offset_hz"])
                p=remap_to_baseband(z[f"psd_{stage}_w_hz"],cen)
                pad=remap_to_baseband(z["psd_padding_w_hz"],cen)
                vals.append(width(modulation_psd(p,pad)[0],.95))
            stage95[stage]=float(np.nanmedian(vals))
        content_obw=float(b.content_target_obw99_hz.median())
        full_obw=float(b.full_target_obw99_hz.median())
        table.append(dict(rate_ksps=rate,nominal_fps=rate/100,
                          image_pixel_duration_s=payload,
                          content_duration_s=content,
                          full_frame_duration_s=full,
                          zero_fill_duration_s=full-content,
                          measured_payload_obw99_median_hz=obw,
                          measured_modulation_only_obw99_median_hz=modulation_obw,
                          measured_baseband_payload_modulation_obw95_median_hz=modulation_obw95,
                          measured_baseband_content_excess_obw95_median_hz=stage95["content"],
                          measured_baseband_full_excess_obw95_median_hz=stage95["full"],
                          measured_content_obw99_median_hz=content_obw,
                          measured_full_obw99_median_hz=full_obw,
                          measured_payload_direct_floor_obw99_median_hz=float(b.payload_obw99_hz.median()),
                          measured_capture_wide_obw99_median_hz=float(b.payload_capture_wide_obw99_hz.median()),
                          payload_bandwidth_time_hz_s=obw*payload,
                          modulation_only_bandwidth_time_hz_s=modulation_obw*payload,
                          baseband_payload_modulation_bwt95_hz_s=modulation_obw95*payload,
                          baseband_content_excess_bwt95_hz_s=stage95["content"]*content,
                          baseband_full_excess_bwt95_hz_s=stage95["full"]*full,
                          content_bandwidth_time_hz_s=content_obw*content,
                          full_bandwidth_time_hz_s=full_obw*full,
                          payload_fraction_of_frame=payload/full,
                          content_fraction_of_frame=content/full,
                          mean_psnr_db=a.psnr.mean(),median_psnr_db=a.psnr.median(),
                          mean_ssim=a.ssim.mean(),p5_psnr_db=a.psnr.quantile(.05)))
    pd.DataFrame(table).to_csv(OUT/"rate_bandwidth_quality.csv",index=False)
    # Diagnostics are descriptive, not causal; within-rate ranks avoid rate
    # confounding and highlight the restricted successful-frame population.
    diag_cols=("pilot_corr_min","pilot_corr_mean","pilot_corr_std",
               "pilot_offset_rms","frequency_offset_hz",
               "frequency_fit_residual_radians","calibration_phase_span",
               "calibration_step_cv","last_samples_per_pixel",
               "corrected_phase_step_count")
    corr=[]
    for rate,g in q.groupby("rate_ksps"):
        for c in diag_cols:
            corr.append(dict(rate_ksps=rate,metadata_field=c,
                             pearson_r_psnr=g[c].corr(g.psnr),
                             spearman_r_psnr=g[c].rank().corr(g.psnr.rank()),
                             n=len(g)))
    pd.DataFrame(corr).to_csv(OUT/"metadata_quality_correlations.csv",index=False)
    plots(q,iq,patt,pd.DataFrame(table),boots)


def plots(q,iq,patt,table,boots):
    colors=plt.cm.viridis(np.linspace(.08,.92,5))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    means=q.groupby("rate_ksps")[["psnr","ssim"]].mean()
    # 1,2. Rate and nominal FPS have a deterministic one-to-one mapping.
    for name,xlab,x in (("01_quality_vs_sampling_rate","Sampling rate (kSPS)",np.array(RATES)),
                        ("02_quality_vs_nominal_fps","Nominal frame rate (fps)",np.arange(1,6))):
        fig,axes=plt.subplots(1,2,figsize=(8.3,3.2))
        for ax,m,ylabel in zip(axes,("psnr","ssim"),("PSNR (dB)","SSIM")):
            bs=boots[boots.metric==m].sort_values("rate_ksps")
            y=means[m].to_numpy();lo=y-bs.ci95_low.to_numpy();hi=bs.ci95_high.to_numpy()-y
            ax.errorbar(x,y,yerr=[lo,hi],marker="o",capsize=3,color="#176785")
            ax.set(xlabel=xlab,ylabel=ylabel,xticks=x)
        save(name)
    # 3. One CDF per metric, all 135000 values supplied in image_metrics.csv.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,m in zip(axes,("psnr","ssim")):
        for rate,color in zip(RATES,colors):
            vals=np.sort(q.loc[q.rate_ksps==rate,m].dropna().to_numpy())
            ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),label=f"{rate} kSPS",color=color)
        ax.set(xlabel="PSNR (dB)" if m=="psnr" else "SSIM",ylabel="CDF")
    axes[0].legend(fontsize=8);save("03_quality_cdf")
    # 4. Complexity bins are computed from GT in actual snake scan order.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    grouped=q.groupby(["rate_ksps","complexity_quintile"])[["psnr","ssim"]].mean()
    for ax,m in zip(axes,("psnr","ssim")):
        for rate,color in zip(RATES,colors):
            a=grouped.loc[rate,m];ax.plot(a.index,a.values,marker="o",color=color,label=f"{rate} kSPS")
        ax.set(xlabel="GT snake-scan difference-energy quintile",ylabel="PSNR (dB)" if m=="psnr" else "SSIM",xticks=range(1,6))
    axes[0].legend(fontsize=8);save("04_quality_vs_complexity")
    # 5. Temporal differences are only within an original scene.
    fig,ax=plt.subplots(figsize=(5.4,3.4))
    a=q.groupby("rate_ksps")[["temporal_difference_error","temporal_gt_energy","temporal_rx_energy"]].mean()
    ax.plot(a.index,a.temporal_difference_error,marker="o",label="Temporal difference RMSE")
    ax.set(xlabel="Sampling rate (kSPS)",ylabel="Temporal difference RMSE (gray levels)",xticks=RATES)
    save("05_temporal_difference_preservation")
    # 6. Pilot correlation and calibration residual vs quality, within rates.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    sample=q.groupby("rate_ksps",group_keys=False).sample(n=1500,random_state=42)
    for rate,color in zip(RATES,colors):
        s=sample[sample.rate_ksps==rate]
        axes[0].scatter(s.pilot_corr_min,s.psnr,s=2,alpha=.25,color=color,label=f"{rate} kSPS")
        axes[1].scatter(s.frequency_fit_residual_radians,s.psnr,s=2,alpha=.25,color=color)
    axes[0].set(xlabel="Minimum pilot correlation",ylabel="PSNR (dB)")
    axes[1].set(xlabel="Frequency-fit residual (rad)",ylabel="PSNR (dB)")
    axes[0].legend(fontsize=7,markerscale=3);save("06_decoder_metadata_vs_quality")
    reds=iq[iq.kind=="reds"]; pattern=iq[iq.kind=="pattern"]
    # 7. Baseband PSD after measured-IF recentering and tone removal.
    fig,ax=plt.subplots(figsize=(7,3.5))
    for rate,color in zip(RATES,colors):
        z=np.load(OUT/"psd_npz"/f"reds_{rate}_0001.npz")
        f=z["frequency_hz"]/1000
        cen=float(z["carrier_offset_hz"])
        p=remap_to_baseband(z["psd_payload_w_hz"],cen)
        pad=remap_to_baseband(z["psd_padding_w_hz"],cen)
        mod=modulation_psd(p,pad)[0]
        ax.plot(f,10*np.log10(mod+1e-25),label=f"{rate} kSPS",color=color,lw=1)
    ax.set(xlim=(-70,70),xlabel="Baseband modulation frequency (kHz)",ylabel="Detected modulation PSD (dB/Hz)")
    ax.legend(fontsize=8);save("07_same_reds_frame_psd")
    # 8. Ten paired images at five rates.
    fig,ax=plt.subplots(figsize=(6,3.5))
    data=[reds[reds.rate_ksps==r].payload_carrier_removed_obw95_hz.to_numpy()/1000 for r in RATES]
    ax.boxplot(data,tick_labels=[str(r) for r in RATES]);ax.set(xlabel="Sampling rate (kSPS)",ylabel="Baseband modulation OBW95 (kHz)")
    save("08_ten_reds_obw_distribution")
    # 9,10. Separate absolute and normalized bandwidth.
    for name,column,ylabel,scale in (("09_obw_vs_sampling_rate","payload_carrier_removed_obw95_hz","Baseband modulation OBW95 (kHz)",1e3),
                                     ("10_obw_per_sampling_rate","payload_carrier_removed_obw95_hz","Baseband OBW95 / pixel rate",1)):
        fig,ax=plt.subplots(figsize=(5.4,3.4))
        x=reds.groupby("rate_ksps")[column].median()
        if name=="10_obw_per_sampling_rate":x=x/(x.index.to_numpy()*1000)
        else:x=x/scale
        ax.plot(x.index,x.values,marker="o");ax.set(xlabel="Sampling rate (kSPS)",ylabel=ylabel,xticks=RATES)
        save(name)
    # 11. Natural vs random; only one random frame per rate.
    fig,ax=plt.subplots(figsize=(5.4,3.4))
    n=reds.groupby("rate_ksps").payload_carrier_removed_obw95_hz.median()/1000
    rnd=pattern[pattern.number==5].set_index("rate_ksps").payload_carrier_removed_obw95_hz/1000
    ax.plot(n.index,n.values,marker="o",label="Natural images: median of 10")
    ax.plot(rnd.index,rnd.values,marker="s",label="Random pixels: one frame")
    ax.set(xlabel="Sampling rate (kSPS)",ylabel="Baseband modulation OBW95 (kHz)",xticks=RATES)
    ax.text(.02,.02,"Separate captures; comparison is descriptive",
            transform=ax.transAxes,fontsize=7,va="bottom")
    ax.legend(fontsize=8);save("11_natural_vs_random_pixels")
    # 12. Baseband modulation spectrogram; persistent IF and padding reference
    # are removed for display only. Each time tile remains a raw-IQ FFT.
    from iq_spectrum import DATA,FS,NFFT,WIN
    path=DATA/"IQ_REDS_select"/"500KSPS_IQ"/"received_analog_v2_0001.fc32"
    x=np.memmap(path,dtype="<c8");centers=np.linspace(10000+NFFT//2,len(x)-10000-NFFT//2,240).astype(int)
    spec=np.array([np.fft.fftshift(abs(np.fft.fft(x[c-NFFT//2:c+NFFT//2]*WIN))**2) for c in centers]).T
    spec=spec/(FS*np.sum(WIN**2))
    f=np.fft.fftshift(np.fft.fftfreq(NFFT,1/FS));carrier=reds[(reds.rate_ksps==500)&(reds.number==1)].carrier_offset_hz.iloc[0]
    mask=abs(f-carrier)<=50000;times=(centers-10000)/FS
    z=np.load(OUT/"psd_npz"/"reds_500_0001.npz")
    pad=z["psd_padding_w_hz"]
    pay=remap_to_baseband(z["psd_payload_w_hz"],carrier)
    pad_base=remap_to_baseband(pad,carrier)
    sigma=modulation_psd(pay,pad_base)[1]
    mod_spec=np.maximum(spec-pad[:,None]-5*sigma,0)
    mod_spec[np.abs(f-carrier)<1000,:]=0
    np.savez_compressed(OUT/"spectrogram_500ksps_reds1.npz",time_s=times,
                        baseband_frequency_hz=f[mask]-carrier,
                        modulation_excess_psd_w_hz=mod_spec[mask])
    fig,ax=plt.subplots(figsize=(7.5,3.7))
    im=ax.pcolormesh(times,(f[mask]-carrier)/1000,10*np.log10(mod_spec[mask]+1e-25),shading="auto",cmap="magma",vmin=-155,vmax=-110)
    ax.axvline(float(reds[reds.rate_ksps==500].content_duration_s.iloc[0]),color="white",ls="--",lw=.8,label="Protocol content end")
    ax.set(xlabel="Time from estimated frame start (s)",ylabel="Baseband modulation frequency (kHz)")
    fig.colorbar(im,ax=ax,label="Detected modulation PSD (dB/Hz)")
    ax.legend(fontsize=7);save("12_analog_frame_spectrogram")
    # 13. Payload and full protocol resource are distinct.
    fig,ax=plt.subplots(figsize=(5.5,3.4))
    ax.plot(table.rate_ksps,table.baseband_payload_modulation_bwt95_hz_s/1000,marker="o",label="Image pixels")
    ax.plot(table.rate_ksps,table.baseband_content_excess_bwt95_hz_s/1000,marker="^",label="Protocol content excess")
    ax.plot(table.rate_ksps,table.baseband_full_excess_bwt95_hz_s/1000,marker="s",label="Full frame excess")
    ax.set(xlabel="Sampling rate (kSPS)",ylabel="Bandwidth-time product (kHz s)",xticks=RATES)
    ax.legend(loc="upper right",fontsize=7)
    save("13_bandwidth_time_product")
    # Extra diagnostic figure for the five fixed-number test patterns.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for num,g in patt.groupby("number"):
        axes[0].plot(g.rate_ksps,g.psnr,marker="o",label=g.pattern.iloc[0].split('_',1)[1])
    axes[0].set(xlabel="Sampling rate (kSPS)",ylabel="Pattern PSNR (dB)",xticks=RATES)
    axes[0].legend(fontsize=7)
    stripe=patt[patt.number==3]
    random=patt[patt.number==5]
    axes[1].plot(stripe.rate_ksps,stripe.stripe_contrast_retention,marker="o",label="Vertical-stripe contrast")
    axes[1].plot(random.rate_ksps,random.random_adjacent_difference_retention,marker="s",label="Random adjacent-difference energy")
    axes[1].set(xlabel="Sampling rate (kSPS)",ylabel="Retention ratio",xticks=RATES)
    axes[1].legend(fontsize=7);save("14_test_pattern_distortion")
    fig,ax=plt.subplots(figsize=(5.6,3.5))
    for metric,label,color in (("low_frequency_retention","Low-frequency variance ratio","#176785"),
                               ("high_frequency_retention","High-frequency variance ratio","#a34a28")):
        bs=boots[boots.metric==metric].sort_values("rate_ksps")
        ax.errorbar(bs.rate_ksps,bs.scene_boot_mean,
                    yerr=[bs.scene_boot_mean-bs.ci95_low,bs.ci95_high-bs.scene_boot_mean],
                    marker="o",capsize=3,label=label,color=color)
    ax.set(xlabel="Sampling rate (kSPS)",ylabel="RX / GT component variance",xticks=RATES)
    ax.legend(fontsize=8);save("15_spatial_frequency_retention")


if __name__=="__main__":summarize()
