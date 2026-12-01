"""GT-conditioned BMP boundary, asymmetric edge, and FIR-residual diagnostics.

Training/validation/test scenes remain disjoint. These are offline equivalent
models, not a replacement receiver or unknown-GT recovery performance.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from analog_data_analysis import DATA,OUT,RATES,load_gray
from iq_spectrum import PATTERNS,SELECTED
from reds_gop_dataset import SPLITS
from stage3_models import pair,matrix,ridge,predict,snake

DEST=OUT/"stage4"


def group_matrix(x,taps,step=32):
    return matrix(x.reshape(12,6400),taps,step)


def fit_group_fir(rate,taps,scenes):
    size=taps+2;G=np.zeros((size,size));b=np.zeros(size)
    for scene in scenes:
        x,y=pair(rate,scene,0)
        v=group_matrix(x,taps)
        a=np.column_stack((np.ones(len(v)),v))
        target=y.reshape(12,6400)[:,::32].ravel()
        G+=a.T@a;b+=a.T@target
    return ridge(G,b)


def group_predict(x,c):
    return predict(x.reshape(12,6400),c).reshape(240,320)


def block_components(snake_error):
    v=snake_error.copy();v[1::2]=v[1::2,::-1]
    lo=v.reshape(30,8,40,8).mean((1,3))
    lo=np.repeat(np.repeat(lo,8,axis=0),8,axis=1)
    return lo,v-lo


def edge_events(x,y,max_events=160):
    """Isolated GT steps in actual within-row snake order; output is diagnostic."""
    found=[]
    g=np.rint(x*255).astype(np.float64);r=y*255
    for row in range(240):
        d=np.diff(g[row]);cand=np.flatnonzero(abs(d)>=64)+1
        cand=cand[(cand>=17)&(cand<=303)]
        if len(cand)>max_events:
            cand=cand[np.linspace(0,len(cand)-1,max_events).astype(int)]
        for col in cand:
            pre=g[row,col-8:col];post=g[row,col:col+8]
            if pre.std()>14 or post.std()>14:continue
            a=float(pre.mean());b=float(post.mean());span=b-a
            if abs(span)<64:continue
            before=r[row,col-8:col];after=r[row,col:col+8]
            rp=float(before.mean());rq=float(after[4:8].mean())
            if abs(rq-rp)<20:continue
            curve=(after-rp)/(rq-rp)
            first=int(min(a,b)//64);last=int(min(3,max(a,b)//64))
            pairkey=f"{first}_{last}"
            # Consecutive plateau run length, measured outward from the edge.
            pre_ok=abs(g[row,col-16:col][::-1]-a)<=20
            post_ok=abs(g[row,col:col+16]-b)<=20
            bad=np.flatnonzero(~pre_ok);prelen=int(bad[0]) if len(bad) else 16
            bad=np.flatnonzero(~post_ok);postlen=int(bad[0]) if len(bad) else 16
            plateau=min(prelen,postlen)
            if plateau<8:continue
            stratum=f"{pairkey}_span{'128+' if abs(span)>=128 else '64-127'}_plateau{'12+' if plateau>=12 else '8-11'}"
            found.append((pairkey,stratum,"rise" if span>0 else "fall",a,b,rp,rq,
                          plateau,curve))
    return found


def training_edge_curves(rate,scenes):
    sums=defaultdict(lambda:np.zeros(8));counts=defaultdict(int)
    count_by_scene=[]
    for scene in scenes:
        x,y=pair(rate,scene,0);events=edge_events(x,y)
        count_by_scene.append(dict(rate_ksps=rate,scene=scene,n_train_edges=len(events)))
        for pairkey,stratum,direction,*other in events:
            curve=other[-1]
            for key in (("all","both"),("all",direction),(pairkey,"both"),
                        (pairkey,direction),(stratum,"both"),(stratum,direction)):
                sums[key]+=curve;counts[key]+=1
    return {k:sums[k]/counts[k] for k in counts},counts,count_by_scene


def choose_curve(curves,counts,pairkey,stratum,direction,symmetric):
    label="both" if symmetric else direction
    key=(stratum,label)
    if counts.get(key,0)>=30:return curves[key],key
    key=(pairkey,label)
    if counts.get(key,0)>=30:return curves[key],key
    key=("all",label)
    return curves[key],key


def evaluate_edges(rate,split,unit,x,y,lut,curves,counts):
    events=edge_events(x,y)
    rows=[]
    for pairkey,stratum,direction,a,b,rp,rq,plateau,obs in events:
        # The normalized curve uses measured endpoints only for identification;
        # independent scoring uses learned GT-conditional gray endpoints.
        p0=float(np.interp(a,np.arange(256),lut*255))
        p1=float(np.interp(b,np.arange(256),lut*255))
        # Recover the raw observed eight samples from its local measured span.
        target=rp+(rq-rp)*obs
        for model in ("static","symmetric","directional"):
            if model=="static":pred=np.full(8,p1);source="static_lut"
            else:
                c,key=choose_curve(curves,counts,pairkey,stratum,direction,model=="symmetric")
                pred=p0+(p1-p0)*c;source="_".join(key)
            rows.append(dict(rate_ksps=rate,split=split,unit=unit,
               direction=direction,endpoint_pair=pairkey,matched_stratum=stratum,
               pre_gt=a,post_gt=b,
               gt_span=abs(b-a),plateau_pixels=plateau,model=model,
               curve_source=source,edge_mse_gray=float(np.mean((target-pred)**2)),
               pre_bias_gray=rp-a,post_bias_gray=rq-b))
    return rows


def residual_features(rate,split,scene,frame,x,y,pred,meta,model):
    e=(y-pred)*255;g=np.rint(x*255).astype(np.int16)
    lo,hi=block_components(e)
    rows=[]
    def add(feature,category,v):
        z=np.asarray(v,dtype=float).ravel()
        rows.append(dict(rate_ksps=rate,split=split,scene=scene,frame=frame,
                 model=model,feature=feature,category=str(category),n=len(z),
                 mean_residual_gray=float(z.mean()),mae_gray=float(np.mean(abs(z))),
                 mse_gray=float(np.mean(z*z))))
    for k in range(4):add("GT_gray_quartile",k,e[(g>=k*64)&(g<(k+1)*64 if k<3 else g<=255)])
    transition=np.diff(g,axis=1);err=e[:,1:]
    masks=(transition<=-64,(transition<0)&(transition>-64),transition==0,
           (transition>0)&(transition<64),transition>=64)
    for name,mask in zip(("fall_64+","fall_1_63","zero","rise_1_63","rise_64+"),masks):
        if mask.any():add("signed_transition",name,err[mask])
    for name,v in (("row_first8",e[:,:8]),("row_last8",e[:,-8:]),
                   ("row_interior",e[:,8:-8]),
                   ("group_first16",e.reshape(12,6400)[:,:16]),
                   ("group_last16",e.reshape(12,6400)[:,-16:])):add("position",name,v)
    for group in range(12):add("group_index",group,e.reshape(12,6400)[group])
    add("spatial_component","low_8x8",lo);add("spatial_component","high_8x8",hi)
    phase=np.asarray(meta["calibration_phase_radians"])
    fit=np.polyfit(np.arange(9),phase,1)
    summary=dict(rate_ksps=rate,split=split,scene=scene,frame=frame,model=model,
       rmse_gray=float(np.sqrt(np.mean(e*e))),
       low_frequency_rmse_gray=float(np.sqrt(np.mean(lo*lo))),
       high_frequency_rmse_gray=float(np.sqrt(np.mean(hi*hi))),
       mean_residual_gray=float(e.mean()),
       pilot_corr_min=float(min(meta["pilot_correlations"])),
       pilot_offset_rms=float(np.sqrt(np.mean(np.asarray(meta["pilot_offsets_samples"])**2))),
       cal_span_rad=float(phase[-1]-phase[0]),
       cal_linearity_rmse_rad=float(np.sqrt(np.mean((phase-np.polyval(fit,np.arange(9)))**2))),
       frequency_offset_hz=float(meta["frequency_offset_hz"]),
       relative_clock_error=float(meta["last_samples_per_pixel"])/5-1)
    return rows,summary


def run(smoke=False):
    dest=OUT/("stage4_smoke" if smoke else "stage4");dest.mkdir(exist_ok=True)
    models=np.load(OUT/"stage3"/"identified_channel_models.npz")
    edge_rows=[];edge_model_rows=[];scene_rows=[];feature_rows=[];coeff={};train_counts=[]
    rates=RATES[:1] if smoke else RATES
    train_scenes=SPLITS["train"][:30] if smoke else SPLITS["train"]
    for rate in rates:
        base=models[f"rate_{rate}_fir_coeff"]
        taps=len(base)-2
        # Full 216-scene train split; group boundaries honor the protocol.
        group_coef=fit_group_fir(rate,taps,train_scenes)
        coeff[f"rate_{rate}_group_continuous_coeff"]=group_coef
        curves,counts,edge_counts=training_edge_curves(rate,train_scenes);train_counts+=edge_counts
        for (pairkey,direction),v in curves.items():
            for offset,value in enumerate(v):
                edge_rows.append(dict(rate_ksps=rate,endpoint_pair=pairkey,
                    direction=direction,offset_pixels=offset,n_train_edges=counts[(pairkey,direction)],
                    normalized_rx_response=value))
        lut=models[f"rate_{rate}_gray_lut"]
        for split,scenes,frames in (("validation",SPLITS["val"][:3] if smoke else SPLITS["val"],(1,)),
                                    ("test",SPLITS["test"][:3] if smoke else SPLITS["test"],(1,51))):
            for scene in scenes:
                for frame in frames:
                    x,y=pair(rate,scene,frame)
                    name=f"{frame:08d}";root=DATA/"receive_REDS"/f"{rate}KSPS"/scene
                    meta=json.loads((root/f"{name}.json").read_text())
                    for model,p in (("row_reset",predict(x,base)),
                                    ("group_continuous",group_predict(x,group_coef))):
                        feat,summary=residual_features(rate,split,scene,frame,x,y,p,meta,model)
                        feature_rows.extend(feat);scene_rows.append(summary)
                    edge_model_rows+=evaluate_edges(rate,split,scene,x,y,lut,curves,counts)
        # Independent test-pattern BMPs: only isolated stripe/checker edges.
        for num in (3,4):
            stem=DATA/"IQ_test"/f"{rate}K_test_IQ"/f"received_analog_v2_{num:04d}"
            gt=load_gray(DATA/"test_patterns_320x240"/PATTERNS[num-1]);rx=load_gray(stem.with_suffix(".bmp"))
            edge_model_rows+=evaluate_edges(rate,"pattern",f"pattern_{num}",
                     snake(gt)/255,snake(rx)/255,lut,curves,counts)
        print(f"{rate} kSPS BMP boundary and edge models complete",flush=True)
    np.savez_compressed(dest/"group_continuous_fir_models.npz",**coeff)
    edge_frame=pd.DataFrame(edge_model_rows)
    edge_frame=edge_frame.groupby(["rate_ksps","split","unit","direction",
                                   "endpoint_pair","matched_stratum","model","curve_source"],as_index=False).agg(
        n_edges=("edge_mse_gray","size"),
        mean_edge_mse_gray=("edge_mse_gray","mean"),
        mean_pre_bias_gray=("pre_bias_gray","mean"),
        mean_post_bias_gray=("post_bias_gray","mean"),
        mean_gt_span=("gt_span","mean"),
        mean_plateau_pixels=("plateau_pixels","mean"))
    for name,rows in (("bmp_fir_boundary_validation.csv",scene_rows),
                      ("fir_residual_features_by_scene.csv",feature_rows),
                      ("edge_response_train_curves.csv",edge_rows),
                      ("edge_model_validation_by_unit.csv",edge_frame),
                      ("edge_train_counts_by_scene.csv",train_counts)):
        pd.DataFrame(rows).to_csv(dest/name,index=False)
    # Only 10 selected IQ captures per rate have actual marker timing.
    timing=pd.read_csv(OUT/"stage4"/"ddc_verification.csv").set_index(["rate_ksps","kind","number"])
    joined=[]
    for rate in rates:
        base=models[f"rate_{rate}_fir_coeff"]
        for num,rel in enumerate(SELECTED,1):
            gt=load_gray(DATA/"GT_320x240"/rel)
            stem=DATA/"IQ_REDS_select"/f"{rate}KSPS_IQ"/f"received_analog_v2_{num:04d}"
            rx=load_gray(stem.with_suffix(".bmp"))
            x=snake(gt)/255;y=snake(rx)/255
            t=timing.loc[(rate,"reds",num)]
            joined.append(dict(rate_ksps=rate,number=num,gt_path=rel,
                fir_residual_rmse_gray=float(np.sqrt(np.mean((y-predict(x,base))**2))*255),
                marker_mapping_max_error_samples=t.max_single_mapping_error_samples,
                marker_peak_width_samples=t.marker_peak_width_median_samples,
                confirmed_markers=t.confirmed_markers))
    pd.DataFrame(joined).to_csv(dest/"iq_selected_residual_timing.csv",index=False)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    run(ap.parse_args().smoke)
