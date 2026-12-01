"""Read-only analysis of the existing analog v2 REDS captures.

Run: python3 analysis/analog_data_analysis.py --smoke
     python3 analysis/analog_data_analysis.py --all
Only NumPy, Pillow, pandas and matplotlib are required. Results are written to
analysis/results; source images, metadata and IQ are never changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "receivedImage"
OUT = ROOT / "analysis" / "results"
RATES = (100, 200, 300, 400, 500)
W, H = 320, 240


def load_gray(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"), dtype=np.float32)
    if a.shape != (H, W):
        raise ValueError(f"unexpected image shape: {path}: {a.shape}")
    return a


def box_mean(a, k=7):
    # Valid local windows. Integral image gives the same 7x7 box weighting
    # throughout and avoids dependency on an incompatible SciPy installation.
    s = np.pad(a.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k*k)


def ssim(a, b):
    # Local, population-variance SSIM; 7x7 uniform valid windows, L=255.
    ma, mb = box_mean(a), box_mean(b)
    va = np.maximum(0, box_mean(a*a) - ma*ma)
    vb = np.maximum(0, box_mean(b*b) - mb*mb)
    cov = box_mean(a*b) - ma*mb
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    return float(np.mean(((2*ma*mb+c1)*(2*cov+c2)) /
                         ((ma*ma+mb*mb+c1)*(va+vb+c2))))


def gradients(a):
    return np.diff(a, axis=1), np.diff(a, axis=0)


def low_high(a):
    # 8x8 block-average lowpass, with original-size reconstruction. The
    # residual is the corresponding highpass; both have identical partition.
    low = np.repeat(np.repeat(a.reshape(30, 8, 40, 8).mean((1, 3)), 8, 0), 8, 1)
    return low, a-low


def metrics(gt, rx, prev_gt=None, prev_rx=None):
    e = rx-gt
    mse = float(np.mean(e*e))
    gx, gy = gradients(gt)
    hx, hy = gradients(rx)
    genergy = float(np.mean(gx*gx) + np.mean(gy*gy))
    henergy = float(np.mean(hx*hx) + np.mean(hy*hy))
    gl, gh = low_high(gt)
    rl, rh = low_high(rx)
    scan = gt.copy()
    scan[1::2] = scan[1::2, ::-1]
    scan = scan.reshape(-1)
    d = dict(psnr=10*math.log10(255**2/mse) if mse else math.inf,
             ssim=ssim(gt, rx), mae=float(np.mean(np.abs(e))),
             rmse=math.sqrt(mse), mean_intensity_bias=float(np.mean(e)),
             gradient_retention=henergy/genergy if genergy else math.nan,
             gradient_error=float((np.mean(np.abs(hx-gx))+np.mean(np.abs(hy-gy)))/2),
             serpentine_difference_energy=float(np.mean(np.diff(scan)**2)),
             low_frequency_retention=float(np.var(rl)/np.var(gl)) if np.var(gl)>0 else math.nan,
             high_frequency_retention=float(np.var(rh)/np.var(gh)) if np.var(gh)>0 else math.nan,
             low_frequency_rmse=float(np.sqrt(np.mean((rl-gl)**2))),
             high_frequency_rmse=float(np.sqrt(np.mean((rh-gh)**2))),
             temporal_difference_error=math.nan,
             temporal_gt_energy=math.nan,
             temporal_rx_energy=math.nan)
    if prev_gt is not None:
        dg, dr = gt-prev_gt, rx-prev_rx
        d["temporal_difference_error"] = float(np.sqrt(np.mean((dr-dg)**2)))
        d["temporal_gt_energy"] = float(np.mean(dg*dg))
        d["temporal_rx_energy"] = float(np.mean(dr*dr))
    return d


def metadata(meta):
    p = np.asarray(meta["pilot_correlations"], dtype=float)
    o = np.asarray(meta["pilot_offsets_samples"], dtype=float)
    c = np.asarray(meta["calibration_phase_radians"], dtype=float)
    return dict(pilot_corr_min=float(p.min()), pilot_corr_mean=float(p.mean()),
                pilot_corr_std=float(p.std()), pilot_offset_rms=float(np.sqrt(np.mean(o*o))),
                frequency_offset_hz=float(meta["frequency_offset_hz"]),
                frequency_fit_residual_radians=float(meta["frequency_fit_residual_radians"]),
                calibration_phase_span=float(c[-1]-c[0]),
                calibration_step_cv=float(np.std(np.diff(c))/abs(np.mean(np.diff(c)))),
                calibration_phase_start=float(c[0]),
                last_samples_per_pixel=float(meta["last_samples_per_pixel"]),
                corrected_phase_step_count=len(meta["corrected_phase_step_samples"]))


def image_rows(smoke=False):
    gt_root = DATA / "GT_320x240"
    paths = sorted(gt_root.glob("*/*.png"))
    if len(paths) != 27000:
        raise ValueError(f"expected 27000 GT images, found {len(paths)}")
    if smoke:
        paths = [p for p in paths if p.stem in ("00000000", "00000001")][:8]
    for rate in RATES:
        prev_scene, prev_gt, prev_rx = None, None, None
        for n, gp in enumerate(paths):
            rel = gp.relative_to(gt_root)
            rp = DATA / "receive_REDS" / f"{rate}KSPS" / rel.with_suffix(".bmp")
            jp = rp.with_suffix(".json")
            if not rp.is_file() or not jp.is_file():
                raise FileNotFoundError(f"missing pair for {gp}: {rp} / {jp}")
            gt, rx = load_gray(gp), load_gray(rp)
            m = json.loads(jp.read_text())
            if m["pixel_rate_hz"] != rate*1000 or m["frame_byte_slots"] != 100000 or m["scan_order"] != "serpentine":
                raise ValueError(f"metadata mismatch: {jp}")
            scene = rel.parts[0]
            row = dict(rate_ksps=rate, nominal_fps=rate//100, scene=scene,
                       frame=int(gp.stem), relative_path=rel.as_posix())
            row.update(metrics(gt, rx, prev_gt if scene==prev_scene else None,
                               prev_rx if scene==prev_scene else None))
            row.update(metadata(m))
            yield row
            prev_scene, prev_gt, prev_rx = scene, gt, rx
            if n and n % 5000 == 0:
                print(f"rate {rate}: {n}/{len(paths)}", flush=True)


def write_rows(path, rows):
    it = iter(rows)
    first = next(it)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first), extrasaction="ignore")
        w.writeheader(); w.writerow(first)
        for row in it: w.writerow(row)


def run_images(smoke=False):
    dest = OUT / ("smoke_image_metrics.csv" if smoke else "image_metrics.csv")
    write_rows(dest, image_rows(smoke))
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.smoke == args.all:
        ap.error("choose --smoke or --all")
    run_images(args.smoke)
