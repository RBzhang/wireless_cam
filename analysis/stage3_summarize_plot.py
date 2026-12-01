"""Stage-3 scene/capture bootstrap, derived tables and English paper figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_data_analysis import OUT,RATES

DEST=OUT/"stage3";FIG=DEST/"figures"


def boot(frame,groups,metrics,unit="scene",nboot=2000):
    rng=np.random.default_rng(20261201);rows=[]
    for keys,g in frame.groupby(groups):
        if not isinstance(keys,tuple):keys=(keys,)
        if unit in g.columns:agg=g.groupby(unit)[metrics].mean()
        else:agg=g[metrics]
        for m in metrics:
            a=agg[m].dropna().to_numpy(dtype=float)
            if not len(a):continue
            draw=rng.integers(0,len(a),(nboot,len(a)))
            b=a[draw].mean(1)
            rows.append(dict(zip(groups,keys),metric=m,n_units=len(a),
                             mean=float(a.mean()),median=float(np.median(a)),
                             ci95_low=float(np.percentile(b,2.5)),
                             ci95_high=float(np.percentile(b,97.5))))
    return pd.DataFrame(rows)


def save(name):
    FIG.mkdir(exist_ok=True)
    plt.tight_layout()
    for ext in ("pdf","svg","png"):
        plt.savefig(FIG/f"{name}.{ext}",dpi=220,bbox_inches="tight")
    plt.close()


def run():
    FIG.mkdir(exist_ok=True)
    p=pd.read_csv(DEST/"pixel_error_by_scene.csv",dtype={"scene":str})
    pc=boot(p,["rate_ksps"],["mean","variance","skewness","excess_kurtosis",
                               "rx_zero_fraction","rx_255_fraction","odd_row_rmse","even_row_rmse"])
    pc.to_csv(DEST/"pixel_scene_bootstrap.csv",index=False)
    t=pd.read_csv(DEST/"temporal_error_correlation.csv",dtype={"scene":str})
    tb=boot(t,["rate_ksps","lag_frames"],["correlation"])
    tb.to_csv(DEST/"temporal_scene_bootstrap.csv",index=False)
    lag=pd.read_csv(DEST/"scan_lag_by_scene.csv",dtype={"scene":str})
    lb=boot(lag,["rate_ksps","lag_pixels"],["source_autocorrelation",
                                               "error_prev_input_correlation",
                                               "rx_prev_input_correlation"])
    lb.to_csv(DEST/"scan_lag_scene_bootstrap.csv",index=False)
    group=pd.read_csv(DEST/"group_error_by_scene.csv",dtype={"scene":str})
    gb=boot(group,["rate_ksps","group"],["mean_mse"])
    gb.to_csv(DEST/"group_scene_bootstrap.csv",index=False)
    calibration=DEST/"calibration_statistics.csv"
    if not calibration.exists():
        calibration=DEST/"calibration_statistics.csv.gz"
    c=pd.read_csv(calibration,dtype={"scene":str})
    # Absolute calibration phase has an arbitrary frame-specific reference.
    # Compare nine-level *shape* only after anchoring every curve to level 0.
    levcols=[f"phase_level_{i}" for i in range(9)]
    rel=c[levcols].sub(c["phase_level_0"],axis=0)
    prev=rel.groupby([c.rate_ksps,c.scene]).shift(1)
    c["cal_shape_change_rms"]=np.sqrt(((rel-prev)**2).mean(axis=1))
    c[["rate_ksps","scene","frame","cal_shape_change_rms"]].to_csv(
        DEST/"calibration_shape_change.csv",index=False)
    fields=[x for x in c.columns if x not in ("scene","frame","rate_ksps")]
    rows=[]
    for rate,g in c.groupby("rate_ksps"):
        for f in fields:
            x=g[f].dropna()
            rows.append(dict(rate_ksps=rate,parameter=f,n=len(x),mean=x.mean(),
                             median=x.median(),std=x.std(),p5=x.quantile(.05),p95=x.quantile(.95)))
    pd.DataFrame(rows).to_csv(DEST/"calibration_rate_summary.csv",index=False)
    cb=boot(c,["rate_ksps"],["cal_span","cal_linear_rmse","cal_shape_change_rms",
                               "pilot_corr_min","pilot_corr_mean","pilot_offset_rms",
                               "relative_sample_clock_error","frequency_offset_hz",
                               "frequency_fit_residual_radians","phase_step_count"])
    cb.to_csv(DEST/"calibration_scene_bootstrap.csv",index=False)
    corr=[]
    for rate,g in c.groupby("rate_ksps"):
        for f in ("cal_span","cal_linear_rmse","cal_shape_change_rms","pilot_corr_min",
                  "pilot_corr_mean","pilot_offset_rms","relative_sample_clock_error",
                  "frequency_offset_hz","frequency_fit_residual_radians","phase_step_count"):
            x=g[f];y=g.rmse
            # Within-scene centering removes stable scene-content differences.
            xd=x-g.groupby("scene")[f].transform("mean")
            yd=y-g.groupby("scene").rmse.transform("mean")
            corr.append(dict(rate_ksps=rate,parameter=f,
                             pearson_all=x.corr(y),pearson_within_scene=xd.corr(yd),
                             spearman_all=x.rank().corr(y.rank()),n=x.notna().sum()))
    pd.DataFrame(corr).to_csv(DEST/"calibration_error_associations.csv",index=False)
    iq=pd.read_csv(DEST/"iq_amplitude_phase_metrics.csv")
    ib=boot(iq[iq.kind=="reds"],["rate_ksps"],["iq_phase_range_rad",
             "relative_modulation_depth","amplitude_phase_coupling","iq_cov_ii","iq_cov_qq"],unit="number")
    ib.to_csv(DEST/"iq_capture_bootstrap.csv",index=False)
    inoi=pd.read_csv(DEST/"iq_noise_statistics.csv")
    boot(inoi[inoi.source=="calibration_plateaus"],["rate_ksps"],
         ["amplitude_residual_sd","phase_residual_sd_rad","amplitude_phase_corr",
          "amplitude_acf_lag1","phase_acf_lag1"],unit="number").to_csv(
              DEST/"iq_noise_capture_bootstrap.csv",index=False)
    im=pd.read_csv(DEST/"iq_model_validation_metrics.csv")
    boot(im[im.kind=="reds"],["rate_ksps","model"],["complex_rmse",
         "amplitude_rmse","phase_rmse_rad","residual_real_lag1"],unit="number").to_csv(
             DEST/"iq_model_capture_bootstrap.csv",index=False)
    pb=pd.read_csv(DEST/"pattern_bmp_model_validation.csv")
    boot(pb[pb.kind=="reds"],["rate_ksps","model"],["rmse_gray",
         "residual_horizontal_lag1"],unit="number").to_csv(
             DEST/"pattern_bmp_model_capture_bootstrap.csv",index=False)
    nm=pd.read_csv(DEST/"noise_model_validation_by_frame.csv",dtype={"scene":str})
    wide=nm.groupby(["rate_ksps","split","scene","model"])[
        "gaussian_nll_nats_per_pixel"].mean().unstack("model")
    pairs=[];rng=np.random.default_rng(20261201)
    for (rate,split),g in wide.groupby(level=["rate_ksps","split"]):
        d=(g["gray_heteroscedastic"]-g["awgn"]).dropna().to_numpy()
        b=d[rng.integers(0,len(d),(2000,len(d)))].mean(1)
        pairs.append(dict(rate_ksps=rate,split=split,n_scenes=len(d),
                          gray_minus_awgn_nll=float(d.mean()),
                          ci95_low=float(np.percentile(b,2.5)),
                          ci95_high=float(np.percentile(b,97.5))))
    pd.DataFrame(pairs).to_csv(DEST/"noise_model_paired_scene_bootstrap.csv",index=False)
    marker=pd.read_csv(DEST/"iq_marker_response.csv")
    mk=[]
    for keys,g in marker.groupby(["rate_ksps","kind","number"]):
        a=g.contrast_amplitude.to_numpy();phase=np.unwrap(g.contrast_phase_rad.to_numpy())
        mk.append(dict(rate_ksps=keys[0],kind=keys[1],number=keys[2],
                       marker_contrast_amplitude_mean=float(a.mean()),
                       marker_contrast_amplitude_cv=float(a.std()/a.mean()),
                       marker_contrast_phase_sd_rad=float(phase.std()),
                       marker_contrast_vs_pilot_corr=float(g.contrast_amplitude.corr(g.pilot_correlation))))
    mk=pd.DataFrame(mk);mk.to_csv(DEST/"iq_marker_variation.csv",index=False)
    boot(mk[mk.kind=="reds"],["rate_ksps"],["marker_contrast_amplitude_cv",
         "marker_contrast_phase_sd_rad"],unit="number").to_csv(
             DEST/"iq_marker_capture_bootstrap.csv",index=False)
    m=np.load(DEST/"identified_channel_models.npz")
    pm=np.load(DEST/"identified_pattern_bmp_models.npz")
    qm=np.load(DEST/"identified_iq_channel_models.npz")
    freqrows=[]
    for rate in RATES:
        for source,package in (("REDS_BMP",m),("random_pattern_BMP",pm),("random_pattern_IQ",qm)):
            for kind in ("fir","hammerstein"):
                h=package[f"rate_{rate}_{kind}_impulse"]
                H=np.fft.fft(h,1024)[:513]
                db=20*np.log10(abs(H)/max(abs(H[0]),1e-12)+1e-12)
                for k,v in enumerate(db):
                    freqrows.append(dict(rate_ksps=rate,source=source,model=kind,
                                         cycles_per_pixel=k/1024,
                                         modulation_frequency_hz=k*rate*1000/1024,
                                         gain_relative_dc_db=float(v)))
    pd.DataFrame(freqrows).to_csv(DEST/"equivalent_frequency_response.csv",index=False)
    rows=[]
    for rate in RATES:
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz")
        a=z["acf"];mid=32;h=a[mid,mid:]/a[mid,mid];v=a[mid:,mid]/a[mid,mid]
        def length(x):
            at=np.flatnonzero(x<np.exp(-1))
            return int(at[0]) if len(at) else np.nan
        for kind in ("fir","hammerstein"):
            impulse=m[f"rate_{rate}_{kind}_impulse"]
            e=np.cumsum(impulse**2)/np.sum(impulse**2)
            rows.append(dict(rate_ksps=rate,model=kind,
                             horizontal_error_corr_length_px=length(h),
                             vertical_error_corr_length_px=length(v),
                             impulse_energy_95_lag_px=int(np.searchsorted(e,.95)),
                             isi_energy_fraction=float(m[f"rate_{rate}_{kind}_isi_energy_fraction"])))
    pd.DataFrame(rows).to_csv(DEST/"effective_memory_and_correlation_lengths.csv",index=False)
    # Deterministic stripe periodicity of the all-frame mean error map.
    stripe=[]
    for rate in RATES:
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz")
        for dim,key in (("row","row_mean_error"),("column","column_mean_error")):
            x=z[key].astype(float);idx=np.linspace(-1,1,len(x))
            x=x-np.polyval(np.polyfit(idx,x,3),idx)
            f=np.fft.rfftfreq(len(x));power=abs(np.fft.rfft(x))**2
            power[f<1/80]=0
            j=1+np.argmax(power[1:]);stripe.append(dict(rate_ksps=rate,direction=dim,
                dominant_period_pixels=float(1/f[j]),dominant_bin_power_fraction=float(power[j]/power.sum())))
    pd.DataFrame(stripe).to_csv(DEST/"stripe_periodicity.csv",index=False)
    plots(pc,tb,lb,gb,c,iq,im,m)


def plots(pc,tb,lb,gb,c,iq,im,models):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    colors=plt.cm.viridis(np.linspace(.08,.92,5))
    hist=np.stack([np.load(DEST/f"rate_{r}_spatial_and_position.npz")["error_histogram"] for r in RATES])
    xx=np.arange(-255,256)
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for r,h,color in zip(RATES,hist,colors):
        ax[0].plot(xx,h/h.sum(),label=f"{r} kSPS",color=color)
        ax[1].plot(xx,np.cumsum(h)/h.sum(),color=color)
    ax[0].set(xlim=(-100,120),yscale="log",ylim=(1e-6,.1),xlabel="Pixel error (RX − GT)",ylabel="Probability mass")
    ax[1].set(xlim=(-100,120),xlabel="Pixel error (RX − GT)",ylabel="CDF")
    ax[0].legend(fontsize=7);save("01_pixel_error_distribution")
    q=pd.read_csv(DEST/"conditional_gray_statistics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=q[q.rate_ksps==rate];ax[0].plot(g.gt_gray,g["mean"],label=f"{rate} kSPS",color=color)
        ax[1].plot(g.gt_gray,np.sqrt(g.variance),color=color)
    ax[0].set(xlabel="GT gray level",ylabel="Conditional mean error (gray)")
    ax[1].set(xlabel="GT gray level",ylabel="Conditional error SD (gray)")
    ax[0].legend(fontsize=7);save("02_gray_dependent_distortion")
    tr=pd.read_csv(DEST/"scan_order_isi_statistics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=tr[tr.rate_ksps==rate];sel=g[g["count"]>5000]
        ax[0].plot(sel.signed_transition,sel.mean_error,color=color,label=f"{rate} kSPS")
        v=g.assign(magnitude=g.signed_transition.abs()).groupby("magnitude").apply(
            lambda z:np.sum(z["count"]*z.mean_error)/max(z["count"].sum(),1),include_groups=False)
        ax[1].plot(v.index,v.values,color=color)
    ax[0].set(xlabel="Signed GT transition (gray)",ylabel="Mean current-pixel error (gray)")
    ax[1].set(xlabel="GT transition magnitude (gray)",ylabel="Mean current-pixel error (gray)")
    ax[0].legend(fontsize=7);save("03_transition_dependent_error")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        for j,metric in enumerate(("source_autocorrelation","error_prev_input_correlation")):
            g=lb[(lb.rate_ksps==rate)&(lb.metric==metric)].sort_values("lag_pixels")
            ax[j].plot(g.lag_pixels,g["mean"],color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Previous pixel lag",ylabel="GT scan-order autocorrelation")
    ax[1].set(xlabel="Previous pixel lag",ylabel="Error vs previous GT correlation")
    ax[0].legend(fontsize=7);save("04_source_correlation_and_link_memory")
    edge=pd.read_csv(DEST/"natural_edge_response.csv")
    fig,ax=plt.subplots(figsize=(5.6,3.5))
    for rate,color in ((100,colors[0]),(500,colors[-1])):
        for direction,style in (("rise","-"),("fall","--")):
            g=edge[(edge.rate_ksps==rate)&(edge.direction==direction)&
                   (edge.gray_span=="128+")&(edge.texture=="smooth")].sort_values("offset_pixels")
            ax.plot(g.offset_pixels,g.mean_normalized_rx,style,color=color,label=f"{rate} kSPS {direction}")
    ax.set(xlabel="Pixels from natural GT transition",ylabel="Normalized received gray response")
    ax.legend(fontsize=7);save("05_natural_edge_response")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz");a=z["acf"];mid=32
        ax[0].plot(np.arange(1,33),a[mid,mid+1:]/a[mid,mid],color=color,label=f"{rate} kSPS")
        ax[1].plot(np.arange(1,33),a[mid+1:,mid]/a[mid,mid],color=color)
    ax[0].set(xlabel="Horizontal pixel lag",ylabel="Error autocorrelation")
    ax[1].set(xlabel="Vertical pixel lag",ylabel="Error autocorrelation")
    ax[0].legend(fontsize=7);save("06_spatial_error_correlation")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=tb[tb.rate_ksps==rate].sort_values("lag_frames")
        ax[0].plot(g.lag_frames,g["mean"],marker="o",ms=2,color=color,label=f"{rate} kSPS")
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz")
        ax[1].plot(np.arange(240),z["row_mean_error"],color=color)
    ax[0].set(xlabel="Within-scene frame lag",ylabel="Error correlation (1-in-8 pixel grid)")
    ax[1].set(xlabel="Image row",ylabel="All-frame mean error (gray)")
    ax[0].legend(fontsize=7);save("07_temporal_error_and_row_structure")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=gb[gb.rate_ksps==rate].sort_values("group")
        ax[0].plot(g.group+1,np.sqrt(g["mean"]),marker="o",ms=2,color=color,label=f"{rate} kSPS")
    assoc=pd.read_csv(DEST/"calibration_error_associations.csv")
    for f in ("pilot_corr_min","cal_linear_rmse","pilot_offset_rms"):
        g=assoc[assoc.parameter==f];ax[1].plot(g.rate_ksps,g.pearson_within_scene,marker="o",label=f)
    ax[0].set(xlabel="Protocol group (20 rows)",ylabel="Group error RMSE (gray)")
    ax[1].set(xlabel="Sampling rate (kSPS)",ylabel="Within-scene metadata/error Pearson r")
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save("08_group_and_metadata_effects")
    levels=np.array([0,32,64,96,128,160,192,224,255])
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=c[c.rate_ksps==rate]
        phases=g[[f"phase_level_{i}" for i in range(9)]].to_numpy()
        phases-=phases[:,[0]]
        ax[0].plot(levels,phases.mean(0),marker="o",color=color,label=f"{rate} kSPS")
        z=pc[(pc.rate_ksps==rate)&(pc.metric=="mean")]
        ax[1].errorbar([rate],z["mean"],yerr=[z["mean"]-z.ci95_low,z.ci95_high-z["mean"]],
                       color=color,capsize=2,marker="o")
    ax[0].set(xlabel="Calibration gray level",ylabel="Relative calibrated phase (rad)")
    ax[1].set(xlabel="Sampling rate (kSPS)",ylabel="Mean pixel bias (gray)")
    ax[0].legend(fontsize=7);save("09_calibration_phase_and_pixel_bias")
    lev=pd.read_csv(DEST/"iq_gray_response.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        g=lev[(lev.rate_ksps==rate)&(lev.kind=="reds")].sort_values(["number","gray"])
        a=g.groupby("gray").amplitude_mean.mean()
        p=np.stack([np.unwrap(h.phase_mean_rad.to_numpy())-
                    np.unwrap(h.phase_mean_rad.to_numpy())[0] for _,h in g.groupby("number")]).mean(0)
        ax[0].plot(a.index,a.values,label=f"{rate} kSPS",color=color,marker="o",ms=2)
        ax[1].plot(levels,p,color=color,marker="o",ms=2)
    ax[0].set(xlabel="Calibration gray level",ylabel="Equivalent IQ amplitude (USRP units)")
    ax[1].set(xlabel="Calibration gray level",ylabel="Relative equivalent IQ phase (rad)")
    ax[0].legend(fontsize=7);save("10_iq_gray_amplitude_phase_response")
    step=pd.read_csv(DEST/"iq_step_response_metrics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in ((100,colors[0]),(500,colors[-1])):
        for direction,style in (("rise","-"),("fall","--")):
            g=step[(step.rate_ksps==rate)&(step.number==3)&(step.direction==direction)]
            if len(g):ax[0].plot(np.arange(-8,9),g[[f"complex_step_{i}" for i in range(-8,9)]].iloc[0],
                               style,color=color,label=f"{rate} kSPS {direction}")
        z=np.load(DEST/f"noise_spectrum_{rate}ksps.npz")
        ax[1].semilogx(z["frequency_hz"][1:],10*np.log10(z["phase_psd"][1:]+1e-20),color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Pixels from stripe transition",ylabel="Normalized complex step projection")
    ax[1].set(xlabel="Residual phase frequency (Hz)",ylabel="Phase PSD (dB rad²/Hz)")
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save("11_iq_step_and_phase_noise")
    mv=pd.read_csv(DEST/"model_validation_metrics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for name,style in (("awgn","o-"),("gray_heteroscedastic","s-"),("fir","^-"),("hammerstein","d-")):
        g=mv[(mv.split=="test")&(mv.metric=="rmse_gray")&(mv.model==name)].sort_values("rate_ksps")
        ax[0].plot(g.rate_ksps,g["mean"],style,label=name)
    for rate,color in ((100,colors[0]),(500,colors[-1])):
        h=models[f"rate_{rate}_hammerstein_impulse"]
        ax[1].plot(np.arange(len(h)),h,marker="o",ms=2,color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Sampling rate (kSPS)",ylabel="Held-out scene prediction RMSE (gray)")
    ax[1].set(xlabel="Previous pixel lag",ylabel="Hammerstein FIR coefficient")
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save("12_equivalent_model_validation")
    fig,ax=plt.subplots(figsize=(5.5,3.4))
    for name,style in (("awgn","o-"),("gray_heteroscedastic","s-"),("fir","^-"),("hammerstein","d-")):
        g=im[(im.kind=="reds")&(im.model==name)].groupby("rate_ksps").complex_rmse.mean()
        ax.plot(g.index,g.values,style,label=name)
    ax.set(xlabel="Sampling rate (kSPS)",ylabel="Independent-IQ complex RMSE (calibrated units)")
    ax.legend(fontsize=7);save("13_iq_model_cross_validation")
    # 14. Complex calibration trajectory is per capture, not absolute RF gamma.
    lev=pd.read_csv(DEST/"iq_gray_response.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    for panel,rate in enumerate((100,500)):
        g=lev[(lev.rate_ksps==rate)&(lev.kind=="pattern")&(lev.number==5)].sort_values("gray")
        z=g.complex_real.to_numpy()+1j*g.complex_imag.to_numpy();z=(z-z[0])/abs(z[-1]-z[0])
        ax[panel].plot(z.real,z.imag,marker="o")
        for gray,v in zip(g.gray,z):ax[panel].annotate(str(gray),(v.real,v.imag),fontsize=7)
        ax[panel].set(xlabel="Relative I (calibrated units)",ylabel="Relative Q (calibrated units)",
                      title=f"Random pattern, {rate} kSPS")
        ax[panel].axis("equal")
    save("14_equivalent_iq_trajectory")
    # 15. One independent flat-pattern IQ capture per rate; no trial CI.
    noise=pd.read_csv(DEST/"iq_noise_statistics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in zip(RATES,colors):
        z=np.load(DEST/f"noise_spectrum_{rate}ksps.npz")
        hist=z["phase_residual_hist"];edges=z["phase_residual_edges"]
        centers=(edges[1:]+edges[:-1])/2
        ax[0].plot(centers,hist/max(hist.sum(),1),color=color,label=f"{rate} kSPS")
    a=noise[noise.source=="flat_pattern_payload"]
    ax[1].plot(a.rate_ksps,a.phase_residual_sd_rad,marker="o")
    ax[0].set(xlabel="Detrended flat-pattern phase residual (rad)",ylabel="Probability mass")
    ax[1].set(xlabel="Sampling rate (kSPS)",ylabel="Residual phase SD (rad)")
    ax[0].legend(fontsize=7);save("15_flat_pattern_phase_residual")
    # 16. Spatial error PSD from one frame per independent original scene.
    fig,ax=plt.subplots(1,3,figsize=(9,3.4),gridspec_kw={"width_ratios":[1,1,.05]})
    for panel,rate in enumerate((100,500)):
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz")["psd"]
        f=np.fft.fftshift(np.fft.fftfreq(320));y=np.fft.fftshift(np.fft.fftfreq(240))
        image=ax[panel].imshow(10*np.log10(z+1e-6),origin="lower",extent=(f[0],f[-1],y[0],y[-1]),
                               cmap="magma",vmin=12,vmax=60,aspect="auto")
        ax[panel].set(xlabel="Horizontal spatial frequency (cycle/pixel)",
                      ylabel="Vertical spatial frequency (cycle/pixel)",title=f"{rate} kSPS")
    fig.colorbar(image,cax=ax[2],label="Error PSD (dB, gray²/bin)")
    save("16_spatial_error_power_spectrum")
    # 17. Boundaries in actual snake-scan order, pooled over all 12 groups.
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for rate,color in ((100,colors[0]),(500,colors[-1])):
        z=np.load(DEST/f"rate_{rate}_spatial_and_position.npz")
        a=z["group_position_mean_error"].reshape(12,20,320)
        col=a.mean((0,1));row=a.mean((0,2))
        ax[0].plot(np.arange(320),col,color=color,label=f"{rate} kSPS")
        ax[1].plot(np.arange(20),row,marker="o",color=color,label=f"{rate} kSPS")
    ax[0].set(xlabel="Pixel position in transmitted row",ylabel="Mean error (gray)")
    ax[1].set(xlabel="Row position within 20-row group",ylabel="Mean error (gray)")
    ax[0].legend(fontsize=7);save("17_protocol_position_error")
    # 18. Equivalent *BMP* FIR response, with no component-level attribution.
    f=pd.read_csv(DEST/"equivalent_frequency_response.csv")
    fig,ax=plt.subplots(figsize=(5.7,3.5))
    for rate,color in zip(RATES,colors):
        g=f[(f.rate_ksps==rate)&(f.source=="REDS_BMP")&(f.model=="fir")]
        ax.plot(g.cycles_per_pixel,g.gain_relative_dc_db,color=color,label=f"{rate} kSPS")
    ax.axhline(-3,color="black",ls="--",lw=.7)
    ax.set(xlim=(0,.3),ylim=(-45,10),xlabel="Scan-order frequency (cycle/pixel)",
           ylabel="Equivalent FIR gain relative to DC (dB)")
    ax.legend(fontsize=7);save("18_equivalent_bmp_frequency_response")
    # 19. Heteroscedastic marginal likelihood improves but tails remain heavy.
    nm=pd.read_csv(DEST/"noise_model_validation_metrics.csv")
    fig,ax=plt.subplots(1,2,figsize=(9,3.4))
    for model,style in (("awgn","o-"),("gray_heteroscedastic","s-")):
        for panel,metric in enumerate(("gaussian_nll_nats_per_pixel","empirical_3sigma_tail")):
            g=nm[(nm.split=="test")&(nm.model==model)&(nm.metric==metric)].sort_values("rate_ksps")
            ax[panel].plot(g.rate_ksps,g["mean"],style,label=model)
    ax[1].axhline(.0027,color="black",ls="--",lw=.8,label="Gaussian 3σ expectation")
    ax[0].set(xlabel="Sampling rate (kSPS)",ylabel="Held-out marginal Gaussian NLL (nats/pixel)")
    ax[1].set(xlabel="Sampling rate (kSPS)",ylabel="Held-out |residual| > 3σ fraction")
    ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save("19_noise_model_tail_validation")


if __name__=="__main__":run()
