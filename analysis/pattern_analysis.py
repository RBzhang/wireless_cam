"""Fixed-number comparisons for the 25 received test patterns."""
import csv
import json

import numpy as np

from analog_data_analysis import DATA, OUT, RATES, load_gray, metrics, metadata


def corr(a,b):
    a,b=a.ravel(),b.ravel()
    return float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else float('nan')


def analyze(gt,rx,num):
    e=rx-gt
    d=dict(error_variance=float(np.var(e)), error_lag1_x=corr(e[:,:-1],e[:,1:]),
           error_lag1_y=corr(e[:-1],e[1:]), row_error_mean_std=float(e.mean(1).std()),
           column_error_mean_std=float(e.mean(0).std()),
           input_output_corr=corr(gt,rx), input_std=float(gt.std()),output_std=float(rx.std()))
    if num==1:
        d['gray_mean']=float(rx.mean())
        d['row_stripe_amplitude']=float(np.percentile(rx.mean(1),95)-np.percentile(rx.mean(1),5))
        d['column_stripe_amplitude']=float(np.percentile(rx.mean(0),95)-np.percentile(rx.mean(0),5))
    if num==2:
        x=gt.mean(0);y=rx.mean(0)
        slope,intercept=np.polyfit(x,y,1)
        d.update(gray_slope=float(slope),gray_intercept=float(intercept),
                 gray_fit_rmse=float(np.sqrt(np.mean((y-(slope*x+intercept))**2))))
    if num==3:
        # Compare central 50% of GT black/white stripe plateaus.
        profile_gt=gt.mean(0);profile_rx=rx.mean(0)
        edges=np.flatnonzero(np.abs(np.diff(profile_gt))>127)+1
        bright=[];dark=[];widths=[];tails=[]
        for edge in edges:
            left=profile_gt[max(0,edge-8):edge].mean()
            right=profile_gt[edge:min(320,edge+8)].mean()
            pre=profile_rx[max(0,edge-8):max(0,edge-3)].mean()
            post=profile_rx[min(320,edge+3):min(320,edge+8)].mean()
            if right>left: bright.append(post);dark.append(pre)
            else: bright.append(pre);dark.append(post)
            # Width between 10% and 90% of the *observed* local step.
            y=profile_rx[max(0,edge-12):min(320,edge+13)]
            if len(y)>4 and abs(post-pre)>5:
                lo,hi=sorted((pre+.1*(post-pre),pre+.9*(post-pre)))
                cand=np.flatnonzero((y>=lo)&(y<=hi))
                if len(cand):widths.append(float(cand[-1]-cand[0]+1))
            tails.append(float(abs(post-right)-abs(pre-left)))
        d.update(stripe_contrast=float(np.mean(bright)-np.mean(dark)),
                 stripe_contrast_retention=float((np.mean(bright)-np.mean(dark))/255),
                 edge_10_90_width_px=float(np.median(widths)) if widths else float('nan'),
                 edge_post_minus_pre_error=float(np.mean(tails)))
    if num==4:
        dxg,dyg=np.diff(gt,axis=1),np.diff(gt,axis=0)
        dxr,dyr=np.diff(rx,axis=1),np.diff(rx,axis=0)
        d.update(checker_horizontal_edge_retention=float(np.mean(abs(dyr[abs(dyg)>127]))/255),
                 checker_vertical_edge_retention=float(np.mean(abs(dxr[abs(dxg)>127]))/255),
                 checker_odd_row_mae=float(np.mean(abs(e[1::2]))),
                 checker_even_row_mae=float(np.mean(abs(e[0::2]))))
    if num==5:
        d['random_adjacent_difference_retention']=float(
            np.mean(np.diff(rx,axis=1)**2)/np.mean(np.diff(gt,axis=1)**2))
    return d


def run():
    patterns=sorted((DATA/'test_patterns_320x240').glob('*.png'))
    if len(patterns)!=5:raise ValueError('expected five test patterns')
    rows=[]
    for rate in RATES:
        for n,gp in enumerate(patterns,1):
            stem=DATA/'IQ_test'/f'{rate}K_test_IQ'/f'received_analog_v2_{n:04d}'
            gt,rx=load_gray(gp),load_gray(stem.with_suffix('.bmp'))
            m=json.loads(stem.with_suffix('.json').read_text())
            row=dict(rate_ksps=rate,pattern=gp.stem,number=n)
            row.update(metrics(gt,rx));row.update(metadata(m));row.update(analyze(gt,rx,n))
            rows.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'pattern_metrics.csv'
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    print(dest)


if __name__=='__main__':run()
