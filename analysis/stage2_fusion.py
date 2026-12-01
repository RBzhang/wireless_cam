"""GOP-17 ideal-keyframe complementarity baselines on saved REDS images.

The only keyframe input is GT at the GOP anchor, explicitly an ideal digital
keyframe. Motion is estimated from that keyframe and the *received analog*
current frame. Current GT is used for evaluation only.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
import pandas as pd

from analog_data_analysis import DATA, OUT, RATES, load_gray, low_high
from reds_gop_dataset import SPLITS

DEST=OUT/"stage2"


def block_ssim(gt,rx):
    # 8x8 nonoverlapping local SSIM, full 320x240 image and L=255. This is
    # reported separately from stage 1's 7x7 sliding-window SSIM.
    a=gt.reshape(30,8,40,8)
    b=rx.reshape(30,8,40,8)
    ma=a.mean((1,3));mb=b.mean((1,3))
    va=np.maximum(0,(a*a).mean((1,3))-ma*ma)
    vb=np.maximum(0,(b*b).mean((1,3))-mb*mb)
    cov=(a*b).mean((1,3))-ma*mb
    c1=(.01*255)**2;c2=(.03*255)**2
    return float(np.mean((2*ma*mb+c1)*(2*cov+c2)/
                         ((ma*ma+mb*mb+c1)*(va+vb+c2))))


def shift_to_current(key_low,rx_low,max_pixels=32):
    # Phase correlation at 4-pixel resolution on lowpass images. The global
    # translation is deliberately simple and can fail on local/deformable
    # motion; no current-frame GT enters this estimator.
    a=key_low[::4,::4]-key_low[::4,::4].mean()
    b=rx_low[::4,::4]-rx_low[::4,::4].mean()
    fa=np.fft.fft2(a);fb=np.fft.fft2(b)
    cross=np.conj(fa)*fb
    cc=np.fft.ifft2(cross/np.maximum(abs(cross),1e-12)).real
    yy,xx=np.unravel_index(np.argmax(cc),cc.shape)
    if yy>cc.shape[0]//2:yy-=cc.shape[0]
    if xx>cc.shape[1]//2:xx-=cc.shape[1]
    sy,sx=int(yy*4),int(xx*4)
    if abs(sy)>max_pixels or abs(sx)>max_pixels:return 0,0,False
    return sy,sx,True


def translate_no_wrap(a,sy,sx):
    out=np.zeros_like(a)
    y0=max(0,sy);y1=min(a.shape[0],a.shape[0]+sy)
    x0=max(0,sx);x1=min(a.shape[1],a.shape[1]+sx)
    if y1>y0 and x1>x0:
        out[y0:y1,x0:x1]=a[y0-sy:y1-sy,x0-sx:x1-sx]
    return out


def quality(gt,image,gt_low,gt_high):
    image=np.clip(image,0,255).astype(np.float32)
    e=image-gt
    mse=float(np.mean(e*e))
    lo,hi=low_high(image)
    return (10*np.log10(255**2/mse) if mse else np.inf,
            block_ssim(gt,image),
            float(np.sqrt(np.mean((lo-gt_low)**2))),
            float(np.sqrt(np.mean((hi-gt_high)**2))))


def run(smoke=False):
    DEST.mkdir(parents=True,exist_ok=True)
    file=DEST/("smoke_fusion_metrics.csv" if smoke else "fusion_frame_metrics.csv")
    scenes=[s for key in ("train","val","test") for s in SPLITS[key]]
    if len(set(scenes))!=270:raise ValueError("dataset split has scene leakage")
    if smoke:scenes=scenes[:2]
    count=0
    with file.open("w",newline="") as handle:
        writer=None
        for scene in scenes:
            for anchor in range(0,84,17):
                key=load_gray(DATA/"GT_320x240"/scene/f"{anchor:08d}.png")
                key_low,key_high=low_high(key)
                for rate in RATES:
                    for frame in range(anchor+1,anchor+17):
                        gt=load_gray(DATA/"GT_320x240"/scene/f"{frame:08d}.png")
                        rx=load_gray(DATA/"receive_REDS"/f"{rate}KSPS"/scene/f"{frame:08d}.bmp")
                        gt_low,gt_high=low_high(gt)
                        rx_low,rx_high=low_high(rx)
                        sy,sx,valid=shift_to_current(key_low,rx_low)
                        fused=rx_low+key_high
                        aligned=rx_low+translate_no_wrap(key_high,sy,sx)
                        row=dict(rate_ksps=rate,scene=scene,frame=frame,
                                 gop_anchor=anchor,keyframe_condition="ideal_digital_keyframe_GT",
                                 motion_shift_y=sy,motion_shift_x=sx,motion_valid=valid)
                        for name,img in (("analog",rx),("key_repeat",key),
                                         ("static_fusion",fused),("motion_fusion",aligned)):
                            p,s,l,h=quality(gt,img,gt_low,gt_high)
                            row.update({f"{name}_psnr":p,f"{name}_ssim_block8":s,
                                        f"{name}_low_rmse":l,f"{name}_high_rmse":h})
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);count+=1
            if int(scene)%30==0:print(f"scene {scene}, {count} non-key frames",flush=True)
    if not smoke and count!=108000:raise ValueError(f"expected 108000, got {count}")
    print(file,count)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--smoke",action="store_true")
    run(ap.parse_args().smoke)
