"""English-label Stage-5 figures from saved aggregate data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_data_analysis import OUT,RATES

DEST=OUT/"stage5";FIG=DEST/"figures"
COLORS=plt.cm.viridis(np.linspace(.1,.9,5))


def save(name):
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","svg","png"):
        plt.savefig(FIG/f"{name}.{ext}",dpi=220,bbox_inches="tight")
    plt.close()


def spur_psd():
    fig,axes=plt.subplots(5,2,figsize=(10,11),layout="constrained")
    for row,rate in enumerate(RATES):
        z=np.load(DEST/f"two_sided_psd_{rate}_flat.npz")
        f=z["frequency_hz"]/1000
        for col,(key,center,span) in enumerate((("raw_psd",-6.1,14),
                                                ("baseband_psd",-(float(z["refined_if_hz"])+6100)/1000,14))):
            ax=axes[row,col];p=z[key]
            mask=abs(f-center)<=span
            ax.plot(f[mask],10*np.log10(np.maximum(p[mask],1e-30)),lw=.9,color=COLORS[row])
            ax.axvline(center,color="firebrick",ls="--",lw=.8)
            ax.set_xlim(center-span,center+span)
            ax.set_ylabel(f"{rate} kSPS\nPSD (dB/Hz)")
            ax.grid(alpha=.2)
            if row==0:ax.set_title("Raw IQ: fixed receiver-coordinate feature" if col==0 else
                                   "After per-file complex downconversion")
            if row==4:ax.set_xlabel("Complex frequency (kHz)")
    save("01_two_sided_raw_and_baseband_spur")


def spur_relation():
    p=pd.read_csv(DEST/"spur_all_75.csv")
    s=pd.read_csv(OUT/"stage4"/"flat_noise_dominant_spurs.csv")
    flat=p[(p.kind=="pattern")&(p.number==1)].merge(s,on="rate_ksps")
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for i,rate in enumerate(RATES):
        q=p[p.rate_ksps==rate]
        for kind,marker in (("reds","o"),("pattern","^")):
            sub=q[q.kind==kind]
            ax[0].scatter(sub.refined_if_hz/1000,sub.raw_candidate_hz/1000,
                marker=marker,s=26,alpha=.8,color=COLORS[i])
    ax[0].axhline(-6.25,color="firebrick",ls="--",lw=1,label="Hypothesized −6.25 kHz")
    ax[0].set(xlabel="Measured IF (kHz)",ylabel="Raw IQ candidate (kHz)",
              title="75 independent IQ captures")
    ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
    observed=flat.peak_baseband_hz/1000
    predicted=(flat.refined_if_hz-flat.raw_candidate_hz)/1000
    ax[1].scatter(predicted,observed,color=COLORS,s=42)
    lim=[min(predicted.min(),observed.min())-5,max(predicted.max(),observed.max())+5]
    ax[1].plot(lim,lim,color="black",ls="--",lw=.8)
    ax[1].set(xlabel="IF − raw spur peak (kHz)",ylabel="Stage-4 phase PSD peak (kHz)",
              title="Phase peak follows the translated feature")
    ax[1].grid(alpha=.2)
    save("02_fixed_spur_and_phase_peak_relation")


def step_methods():
    p=pd.read_csv(DEST/"step_method_bootstrap.csv")
    fig,ax=plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    order=["first_crossing","first_crossing_guard45","sustained_5us",
           "monotone_pava","causal_exponential"]
    labels=["First crossing, −80 µs","First crossing, −45 µs guard",
            "Sustained 5 µs","Monotone PAVA","Causal exponential"]
    for j,direction in enumerate(("rise","fall")):
        for k,(method,label) in enumerate(zip(order,labels)):
            q=p[(p.method==method)&(p.statistic==direction)].sort_values("rate_ksps")
            ax[j].errorbar(q.rate_ksps,q.mean_us,
                yerr=[q.mean_us-q.ci95_lo_us,q.ci95_hi_us-q.mean_us],
                marker="o",capsize=2,lw=1,label=label,color=plt.cm.tab10(k))
        ax[j].set(xlabel="Pixel rate (kSPS)",title=f"Barker {direction}: 10–90% time")
        ax[j].grid(alpha=.2)
    ax[0].set_ylabel("Time (µs), capture-level 95% CI")
    ax[1].legend(fontsize=8,loc="upper right")
    save("03_step_estimator_sensitivity")


def group_model():
    p=pd.read_csv(DEST/"group_fir_complex_frequency_response.csv")
    fit=pd.read_csv(DEST/"group_fir_first_order_fits.csv")
    tau=float(fit[fit.scope=="shared"].tau_us.iloc[0])*1e-6
    fig,ax=plt.subplots(1,3,figsize=(12,3.7),layout="constrained")
    for i,rate in enumerate(RATES):
        q=p[p.rate_ksps==rate]
        ax[0].plot(q.frequency_hz/1000,q.gain_db,color=COLORS[i],label=f"{rate} kSPS")
        ax[1].plot(q.frequency_hz/1000,q.phase_rad,color=COLORS[i])
        ax[2].plot(q.frequency_hz/1000,q.group_delay_us,color=COLORS[i])
    f=np.arange(0,25001,1000)
    ax[0].plot(f/1000,20*np.log10(1/np.sqrt(1+(2*np.pi*f*tau)**2)),
               color="black",ls="--",lw=1.3,label=f"Shared first-order τ={tau*1e6:.2f} µs")
    for a,title,ylabel in zip(ax,("Normalized magnitude","FIR phase","FIR group delay"),
                              ("Gain (dB)","Phase (rad)","Delay (µs)")):
        a.set(xlabel="Temporal frequency (kHz)",ylabel=ylabel,title=title)
        a.grid(alpha=.2)
    ax[0].legend(fontsize=7)
    save("04_group_continuous_bmp_model")


def gt_edges():
    p=pd.read_csv(DEST/"gt_only_edge_scene_bootstrap.csv")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for j,direction in enumerate(("rise","fall")):
        q=p[p.direction==direction].sort_values("rate_ksps")
        x=q.rate_ksps+(-7 if j==0 else 7)
        ax.errorbar(x,q.mean_directional_minus_symmetric_mse,
            yerr=[q.mean_directional_minus_symmetric_mse-q.ci95_lo,
                  q.ci95_hi-q.mean_directional_minus_symmetric_mse],
            marker="o",capsize=3,lw=1.2,label=direction)
    ax.axhline(0,color="black",lw=.8)
    ax.set(xlabel="Pixel rate (kSPS)",ylabel="Directional − symmetric edge MSE (gray²)",
           title="Independent GT-only edge selection; 27 test scenes")
    ax.legend();ax.grid(alpha=.2)
    save("05_gt_only_directional_edge_validation")


def run():
    spur_psd();spur_relation();step_methods();group_model();gt_edges()


if __name__=="__main__":run()
