"""Scene-bootstrap statistics and six requested Stage-2 paper figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_data_analysis import OUT,RATES
from stage2_spatial import BANDS,EDGES
from reds_gop_dataset import SPLITS

DEST=OUT/"stage2"
FIG=DEST/"figures"
METHODS=("analog","key_repeat","static_fusion","motion_fusion")
LABELS=("Received analog","Repeat ideal keyframe","Static frequency fusion",
        "Motion-aligned fusion")


def save(name):
    FIG.mkdir(parents=True,exist_ok=True)
    plt.tight_layout()
    for ext in ("pdf","svg","png"):
        plt.savefig(FIG/f"{name}.{ext}",dpi=240,bbox_inches="tight")
    plt.close()


def ci_of_scene_means(frame,metric,group_cols=("rate_ksps",),nboot=2000):
    rng=np.random.default_rng(20261130)
    rows=[]
    for keys,g in frame.groupby(list(group_cols)):
        if not isinstance(keys,tuple):keys=(keys,)
        a=g.groupby("scene")[metric].mean().dropna().to_numpy()
        draws=rng.integers(0,len(a),size=(nboot,len(a)))
        d=a[draws].mean(1)
        row=dict(zip(group_cols,keys))
        row.update(metric=metric,n_scenes=len(a),mean=float(a.mean()),
                   ci95_low=float(np.percentile(d,2.5)),
                   ci95_high=float(np.percentile(d,97.5)))
        rows.append(row)
    return rows


def spectral_bootstrap(frame,stem,rate,orientation=None,nboot=2000):
    columns=[f"{stem}_{x}" for x in ("gt_power","rx_power","cross_real","cross_imag")]
    seq=frame[frame.rate_ksps==rate].groupby("scene")[columns].sum().to_numpy()
    rng=np.random.default_rng(20261130+rate+len(stem))
    draws=rng.integers(0,len(seq),size=(nboot,len(seq)))
    total=seq.sum(0);boots=seq[draws].sum(1)
    def calc(a):
        pg,pr,cr,ci=np.moveaxis(a,-1,0)
        gain=cr/pg
        ratio=pr/pg
        nmse=(pg+pr-2*cr)/pg
        coherence=(cr*cr+ci*ci)/(pg*pr)
        return np.stack((gain,ratio,nmse,coherence),axis=-1)
    point=calc(total);dist=calc(boots)
    return dict(rate_ksps=rate,band=stem,orientation=orientation or "all",
                gt_power=total[0],rx_power=total[1],cross_real=total[2],
                cross_imag=total[3],gain_real=point[0],power_ratio=point[1],
                nmse=point[2],coherence=point[3],
                **{f"{m}_ci95_low":np.percentile(dist[:,j],2.5)
                   for j,m in enumerate(("gain_real","power_ratio","nmse","coherence"))},
                **{f"{m}_ci95_high":np.percentile(dist[:,j],97.5)
                   for j,m in enumerate(("gain_real","power_ratio","nmse","coherence"))})


def summarize():
    sp=pd.read_csv(DEST/"spatial_frame_metrics.csv",dtype={"scene":str})
    fu=pd.read_csv(DEST/"fusion_frame_metrics.csv",dtype={"scene":str})
    iq=pd.read_csv(DEST/"iq_reference_metrics.csv")
    bb=pd.read_csv(DEST/"baseband_modulation_bandwidth.csv")
    if len(sp)!=135000 or len(fu)!=108000 or len(iq)!=75:
        raise ValueError((len(sp),len(fu),len(iq)))
    if len(bb)!=75:raise ValueError(f"incomplete baseband PSD data: {len(bb)}")
    metrics=("low_pearson","high_pearson","low_nmse","high_nmse",
             "low_rmse","high_rmse","temporal_pearson","temporal_nmse",
             "horizontal_gain_real","vertical_gain_real",
             "horizontal_nmse","vertical_nmse")
    spatial_summary=pd.DataFrame([r for m in metrics for r in ci_of_scene_means(sp,m)])
    spatial_summary.to_csv(DEST/"spatial_rate_bootstrap.csv",index=False)
    band=[];direction=[]
    for rate in RATES:
        for n,stem in enumerate(BANDS):
            a=spectral_bootstrap(sp,stem,rate);a["band_index"]=n;band.append(a)
            for orient in ("horizontal","vertical"):
                b=spectral_bootstrap(sp,f"{orient}_b{n}",rate,orient)
                b["band_index"]=n;direction.append(b)
    band=pd.DataFrame(band);direction=pd.DataFrame(direction)
    band.to_csv(DEST/"spatial_band_cross_spectra.csv",index=False)
    direction.to_csv(DEST/"directional_band_cross_spectra.csv",index=False)
    natural_iq=iq[iq.kind=="reds"].copy()
    natural_iq["scene"]=natural_iq.gt_relative_path.str.split("/").str[0]
    natural_iq=natural_iq.merge(bb,on=["rate_ksps","kind","number"])
    iq_boot=[]
    for metric in ("baseband_modulation_obw90_hz","baseband_modulation_obw95_hz",
                   "baseband_modulation_obw99_hz","ideal_reference_obw95_hz"):
        iq_boot.extend(ci_of_scene_means(natural_iq,metric))
    pd.DataFrame(iq_boot).to_csv(DEST/"iq_selected_scene_bootstrap.csv",index=False)
    fusion=[]
    for method in METHODS:
        for suffix in ("psnr","ssim_block8","low_rmse","high_rmse"):
            for row in ci_of_scene_means(fu,f"{method}_{suffix}"):
                row["method"]=method;row["quality_metric"]=suffix;fusion.append(row)
    fusion=pd.DataFrame(fusion)
    fusion.to_csv(DEST/"fusion_scene_bootstrap.csv",index=False)
    split_lookup={scene:split for split,scenes in SPLITS.items() for scene in scenes}
    fu["split"]=fu.scene.map(split_lookup)
    split_rows=[]
    for split,g in fu.groupby("split"):
        for method in METHODS:
            for suffix in ("psnr","ssim_block8","high_rmse"):
                for row in ci_of_scene_means(g,f"{method}_{suffix}"):
                    row["split"]=split;row["method"]=method;row["quality_metric"]=suffix
                    split_rows.append(row)
    pd.DataFrame(split_rows).to_csv(DEST/"fusion_split_bootstrap.csv",index=False)
    paired=[];rng=np.random.default_rng(837)
    for rate,g in fu.groupby("rate_ksps"):
        for method in METHODS[1:]:
            for suffix in ("psnr","ssim_block8","high_rmse"):
                diff=g.groupby("scene").apply(lambda z:(z[f"{method}_{suffix}"]-
                                                        z[f"analog_{suffix}"]).mean(),
                                              include_groups=False).to_numpy()
                draws=rng.integers(0,len(diff),size=(2000,len(diff)))
                vals=diff[draws].mean(1)
                paired.append(dict(rate_ksps=rate,method=method,metric=suffix,
                                   difference_from_analog=float(diff.mean()),
                                   ci95_low=float(np.percentile(vals,2.5)),
                                   ci95_high=float(np.percentile(vals,97.5))))
    pd.DataFrame(paired).to_csv(DEST/"fusion_paired_scene_bootstrap.csv",index=False)
    plots(spatial_summary,band,direction,iq,bb,fusion)


def plots(spatial,band,direction,iq,bb,fusion):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    colors=plt.cm.viridis(np.linspace(.08,.92,5))
    x=np.arange(5)
    # 1. Spectral coherence (pooled cross spectrum) and spectral NMSE.
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for rate,color in zip(RATES,colors):
        b=band[band.rate_ksps==rate].sort_values("band_index")
        for ax,field in zip(axes,("coherence","nmse")):
            ax.plot(x,b[field],marker="o",label=f"{rate} kSPS",color=color)
            ax.fill_between(x,b[f"{field}_ci95_low"].to_numpy(),
                            b[f"{field}_ci95_high"].to_numpy(),color=color,alpha=.10)
    for ax,y in zip(axes,("Pooled spectral coherence","Spectral NMSE")):
        ax.set(xlabel="Radial spatial-frequency band",ylabel=y,xticks=x,
               xticklabels=("0–1/32","1/32–1/16","1/16–1/8","1/8–1/4","1/4–Nyq"))
    axes[0].legend(fontsize=7);save("01_spatial_frequency_information_preservation")
    # 2. Direction-specific real transfer gain and error; confidence limits
    # remain in directional_band_cross_spectra.csv.
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for rate,style in ((100,"-"),(500,"--")):
        for orientation,color in (("horizontal","#176785"),("vertical","#a34a28")):
            d=direction[(direction.rate_ksps==rate)&(direction.orientation==orientation)].sort_values("band_index")
            lab=f"{orientation.capitalize()} {rate} kSPS"
            axes[0].plot(x,d.gain_real,style,marker="o",color=color,label=lab)
            axes[1].plot(x,d.nmse,style,marker="o",color=color,label=lab)
    for ax,y in zip(axes,("Real cross-spectrum gain","Directional spectral NMSE")):
        ax.set(xlabel="Radial spatial-frequency band",ylabel=y,xticks=x,
               xticklabels=("0–1/32","1/32–1/16","1/16–1/8","1/8–1/4","1/4–Nyq"))
    axes[0].legend(fontsize=7);save("02_directional_frequency_response_distortion")
    # 3. Temporal metrics: one bootstrap unit is one REDS scene.
    fig,axes=plt.subplots(1,2,figsize=(8,3.4))
    for ax,metric,y in zip(axes,("temporal_pearson","temporal_nmse"),
                           ("Frame-difference Pearson correlation","Frame-difference NMSE")):
        d=spatial[spatial.metric==metric].sort_values("rate_ksps")
        ax.errorbar(d.rate_ksps,d["mean"],
                    yerr=[d["mean"]-d.ci95_low,d.ci95_high-d["mean"]],
                    capsize=3,marker="o")
        ax.set(xlabel="Sampling rate (kSPS)",ylabel=y,xticks=RATES)
    save("03_temporal_information_preservation")
    # 4. Each capture is moved from its measured IF to a zero-centered PSD.
    # The intentionally inserted CW is removed before bandwidth measurement.
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for kind,number,color,label in (("reds",1,"#176785","REDS"),
                                    ("pattern",5,"#a34a28","Random pattern")):
        z=np.load(DEST/"baseband_psd_npz"/f"{kind}_200_{number:04d}.npz")
        label=f"{label}, {float(z['measured_if_hz'])/1000:.1f} kHz IF"
        f=z["baseband_frequency_hz"]/1000
        p=z["modulation_psd_w_hz"]
        smooth=np.convolve(p,np.ones(11)/11,mode="same")
        axes[0].plot(f,10*np.log10(smooth/max(smooth.sum(),1e-30)+1e-12),
                     color=color,lw=.8,label=label)
    axes[0].axvspan(-1,1,color="#eeeeee",label="Removed IF tone")
    axes[0].set(xlim=(-60,60),ylim=(-80,0),xlabel="Baseband modulation frequency (kHz)",
                ylabel="Normalized modulation PSD (dB/bin)")
    axes[0].legend(fontsize=7)
    reds=bb[bb.kind=="reds"]
    data=[reds[reds.rate_ksps==r].baseband_modulation_obw95_hz.dropna().to_numpy()/1000 for r in RATES]
    axes[1].boxplot(data,tick_labels=[str(r) for r in RATES])
    axes[1].set(xlabel="Sampling rate (kSPS)",ylabel="Baseband modulation OBW95 (kHz)")
    save("04_baseband_modulation_bandwidth")
    # 5. Ideal vs measured modulation spectra; both relative to their own CW.
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    from iq_spectrum import F
    for col,rate in enumerate((100,500)):
        for row,kind,num in ((0,"reds",3),(1,"pattern",5)):
            ax=axes[row,col]
            z=np.load(DEST/"reference_psd_npz"/f"{kind}_{rate}_{num:04d}.npz")
            bz=np.load(DEST/"baseband_psd_npz"/f"{kind}_{rate}_{num:04d}.npz")
            f=F/1000
            m=bz["modulation_psd_w_hz"]
            i=z["ideal_modulation_psd"]
            smooth=np.ones(11)/11
            m=np.convolve(m,smooth,mode="same")
            i=np.convolve(i,smooth,mode="same")
            mask=np.abs(F)<100000
            ideal_mask=np.abs(F)<100000
            mp=m[mask]/max(float(m.sum()),1e-30)
            ip=i[ideal_mask]/max(float(i.sum()),1e-30)
            ax.plot(F[mask]/1000,10*np.log10(mp+1e-15),label="Measured baseband",lw=.8)
            ax.plot(F[ideal_mask]/1000,10*np.log10(ip+1e-15),label="Ideal phase reference",lw=.8)
            ax.set(xlim=(-100,100),ylim=(-75,0),xlabel="Baseband modulation frequency (kHz)",
                   ylabel="Normalized modulation PSD (dB/bin)",
                   title=f"{'Natural image' if kind=='reds' else 'Random pixels'}, {rate} kSPS")
    axes[0,0].legend(fontsize=7)
    fig.text(.5,.01,"Display smoothing: 11 frequency bins; numerical OBW uses unsmoothed PSD",
             ha="center",fontsize=7)
    save("05_ideal_vs_measured_modulation_spectrum")
    # 6. All baselines use ideal GT keyframe only at GOP anchor.
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for method,label,color in zip(METHODS,LABELS,("#176785","#777777","#b56720","#7e2d84")):
        for ax,metric in zip(axes,("psnr","ssim_block8","high_rmse")):
            d=fusion[(fusion.method==method)&(fusion.quality_metric==metric)].sort_values("rate_ksps")
            ax.plot(d.rate_ksps,d["mean"],marker="o",label=label,color=color)
            ax.fill_between(d.rate_ksps,d.ci95_low,d.ci95_high,color=color,alpha=.10)
    for ax,y in zip(axes,("PSNR (dB)","Block SSIM","High-frequency RMSE")):
        ax.set(xlabel="Sampling rate (kSPS)",ylabel=y,xticks=RATES)
    axes[0].legend(fontsize=7);save("06_digital_analog_complementarity")
    fig,axes=plt.subplots(1,2,figsize=(8,3.4))
    content=iq.merge(bb,on=["rate_ksps","kind","number"])
    for ax,rate in zip(axes,(100,500)):
        g=content[(content.kind=="reds")&(content.rate_ksps==rate)]
        ax.scatter(g.source_snake_lag1_corr,g.baseband_modulation_obw95_hz/1000,
                   label="Measured baseband",color="#176785")
        ax.scatter(g.source_snake_lag1_corr,g.ideal_reference_obw95_hz/1000,
                   label="Ideal phase reference",color="#a34a28",marker="x")
        ax.set(xlabel="GT snake-scan adjacent-pixel correlation",
               ylabel="Modulation OBW95 (kHz)",title=f"{rate} kSPS; 10 natural frames")
    axes[0].legend(fontsize=7);save("07_source_correlation_vs_baseband_bandwidth")
    offset=pd.read_csv(DEST/"fusion_gain_by_gop_offset.csv")
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.4))
    for rate,color in ((100,"#176785"),(500,"#a34a28")):
        d=offset[offset.rate_ksps==rate].sort_values("gop_offset")
        axes[0].plot(d.gop_offset,d.motion_psnr_gain_mean,marker="o",ms=3,color=color,label=f"{rate} kSPS")
        axes[0].fill_between(d.gop_offset,d.motion_psnr_gain_ci95_low,
                             d.motion_psnr_gain_ci95_high,color=color,alpha=.12)
        axes[1].plot(d.gop_offset,d.motion_psnr_win_fraction,marker="o",ms=3,color=color,label=f"{rate} kSPS")
    axes[0].axhline(0,color="black",lw=.8)
    axes[0].set(xlabel="Frames after ideal keyframe",ylabel="Motion fusion − analog PSNR (dB)")
    axes[1].set(xlabel="Frames after ideal keyframe",ylabel="Fraction of frames improved")
    axes[0].legend(fontsize=7);save("08_fusion_gain_vs_gop_offset")


if __name__=="__main__":summarize()
