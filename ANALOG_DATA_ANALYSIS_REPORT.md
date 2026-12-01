# Hybrid Digital–Analog Backscatter Video: analysis of existing analog captures

## Scope and reproducibility

This report uses the existing 27,000 grayscale REDS GT frames, all 135,000
successfully decoded analog BMP/JSON pairs, 50 selected REDS IQ windows and
25 test-pattern IQ windows. No RF receiver, protocol, 35 kHz low-pass filter,
decoder or original capture was changed; no image was re-demodulated. Scripts
and exact commands are in [`analysis/README.md`](analysis/README.md). All
numeric tables, individual Welch PSDs and plot data are in
[`analysis/results/`](analysis/results/); 15 English-labelled figures are
exported as PDF, SVG and PNG in `analysis/results/figures/`.

**200 kSPS capture update (2026-12-01):** The 10 selected REDS IQ and five
test-pattern IQ triplets at this rate were replaced by a new acquisition.
All IQ-dependent numbers and figures below use those current files, identified
in `analysis/results/reacquired_200_iq_manifest.csv`. The separate 135,000-frame
REDS quality baseline was not reacquired; its 200 kSPS row is unchanged.

The smoke run checked four scenes with two file pairs per scene at each rate,
JSON rate and frame-slot fields, and seven example IQ windows from the two
independent acquisition sets.
The full run then checked all 135,000 image/JSON pairs and all 75 complete,
finite FC32 windows against their JSON sample counts. The median PSNR of each
scene's first frame reproduces the values in `RECEIVED_DATA_GUIDE.md` to
rounding: 23.45, 21.10, 20.02, 19.40 and 18.85 dB.

### Definitions

Image comparison uses the stored 320×240 grayscale arrays without alignment,
crop, brightness fit or denoising. PSNR uses peak 255; SSIM uses a 7×7
uniform valid-window local formulation with constants `(0.01×255)^2` and
`(0.03×255)^2`. MAE, RMSE and signed mean bias use `RX − GT`. Gradient
retention is the ratio of the received to GT horizontal-plus-vertical squared
gradient energy; gradient error is the mean absolute gradient difference.
Temporal difference error is the RMSE between consecutive RX and GT frame
differences, calculated only within a scene; each rate has 26,730 temporal
pairs. Complexity is the mean squared first difference after reversing every
odd GT row into the actual serpentine transmit order. The low-frequency
component is an 8×8 block average expanded back to 320×240; high frequency
is the residual. Their variance ratios and component RMSEs are separate
statistics. Variance or gradient ratios can include noise and are not by
themselves measures of faithful detail. The frequency decomposition is used
for analysis only; raw quality metrics still compare unmodified images.

For confidence intervals, scene means are resampled with replacement over
270 video sequences (2,000 draws, fixed seeds). Adjacent frames are never
treated as independent bootstrap units. The per-rate, complexity-bin and
paired-rate intervals are in `scene_bootstrap.csv`,
`complexity_scene_bootstrap.csv` and `paired_scene_rate_differences.csv`.

## A. Full REDS image quality

| Pixel rate (kSPS) | Nominal fps | Mean PSNR (dB) | Scene-bootstrap 95% CI | Median PSNR | P5 PSNR | Mean SSIM |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 23.61 | 23.43–23.77 | 23.44 | 21.17 | 0.682 |
| 200 | 2 | 21.38 | 21.17–21.58 | 21.11 | 18.71 | 0.553 |
| 300 | 3 | 20.35 | 20.13–20.57 | 20.05 | 17.59 | 0.486 |
| 400 | 4 | 19.64 | 19.43–19.87 | 19.32 | 16.89 | 0.439 |
| 500 | 5 | 19.17 | 18.94–19.39 | 18.84 | 16.41 | 0.411 |

The paired scene-mean difference from 100 to 500 kSPS is **−4.44 dB**
(95% scene-bootstrap CI −4.51 to −4.36 dB) and **−0.270 SSIM**
(CI −0.279 to −0.261). The 500 kSPS highest-complexity GT quintile has
16.96 dB mean PSNR versus 22.25 dB in the lowest quintile. This describes
content dependence, not a controlled hardware cause. The mean temporal
difference error rises from 21.74 to 30.14 gray levels over the same rates.

The low-frequency variance ratio changes from 1.004 to 0.898, while the
high-frequency ratio changes from 0.790 to 0.468. Paired by scene, their
100-to-500 kSPS mean changes are −0.105 (CI −0.113 to −0.098) and −0.322
(CI −0.327 to −0.317). High-frequency component RMSE increases from 15.58
to 24.29 gray levels; low-frequency RMSE increases from 6.93 to 15.35.
Together with the test patterns below, the data support **relative preservation
of coarse scene structure and stronger loss of fine texture**. They do not
show that all low-frequency detail is preserved or identify which component
of the physical link caused the loss.

Decoder diagnostics are descriptive covariates from already accepted frames.
Within each rate, Spearman correlation of mean pilot correlation with PSNR is
about −0.22 to −0.20, and minimum pilot correlation about −0.12 to −0.11;
frequency offset and frequency-fit residual are near zero in this simple
association. Stronger pilot matching therefore cannot be used as a surrogate
for image quality here. Scene content and accepted-frame selection can
confound every association. All measured fields and per-rate Pearson/Spearman
coefficients are in `image_metrics.csv` and
`metadata_quality_correlations.csv`.

Figures: `01_quality_vs_sampling_rate`, `02_quality_vs_nominal_fps`,
`03_quality_cdf`, `04_quality_vs_complexity`,
`05_temporal_difference_preservation`, `06_decoder_metadata_vs_quality`,
`15_spatial_frequency_retention`.

## B. Raw-IQ spectrum and bandwidth

All FC32 samples were read as little-endian complex float32 at 5 MSPS,
upstream of the digital receive low-pass filter. Welch PSD uses a 16,384-point
Hann window, 305.18 Hz bin spacing, the same linear-power normalization, and
96 evenly spread candidate windows per full/payload/content/padding stage.
Short Barker-7 markers are also measured in 12 marker-centred windows at this
same resolution, but those windows include neighbouring pixels. The header
and calibration have only three highly overlapping complete windows; their
isolated PSD is correspondingly uncertain. The timing boundary follows the
reference 100,000-slot protocol and the JSON's *estimated* header location;
the latter has filter/resampling delay. The row-marker context and time–frequency
plot show their vicinity without claiming exact RF marker boundaries.

The dominant target peak is observed directly at approximately **50, 100,
150, 200 and 250 kHz** for the five current REDS IQ groups; the current
200 kSPS test-pattern IQ group also peaks near **100 kHz**. The earlier
20 kHz REDS IQ observation belongs to the superseded capture batch and
must not be used for these files. The current GRC `if_freq` default cannot
replace per-file spectral verification. Natural-versus-random comparisons
remain descriptive across separate captures.

The strong line is the **deliberately inserted IF tone** used to avoid the
USRP DC issue. Its frequency differs by rate. The
Stage-2 correction explicitly re-centers each measured Welch PSD to
baseband using its verified IF and excludes the central IF line before
measuring modulation bandwidth. See
[`ANALOG_ANALYSIS_STAGE2_REPORT.md`](ANALOG_ANALYSIS_STAGE2_REPORT.md)
and `analysis/results/stage2/baseband_modulation_bandwidth.csv`. The
carrier-inclusive numbers below are retained only as historical diagnostics;
they must not be interpreted as usable communication bandwidth.

OBW requires a stated treatment of receiver noise and persistent spurs:

1. `payload_target_obw*` is a **target-associated estimate from unfiltered
   raw IQ**. It retains the measured carrier line during the zero-fill stage,
   adds stage-specific excess spectral power above five robust off-signal
   difference scales, and integrates over the entire captured frequency grid.
   The zero-fill PSD is a measured reference, not an assumption of RF silence.
2. `payload_carrier_removed_obw*` is **modulation only**: payload-minus-padding
   excess above the same threshold, with a ±1 kHz carrier notch. A ±100 kHz
   local window is used, with ±50/250 kHz sensitivity columns. This is not
   conventional occupied bandwidth and must be labelled separately.
3. `payload_obw*` directly subtracts a constant outer-band median floor from
   the raw payload PSD and integrates within ±1 MHz of the observed carrier.
   Columns for ±250 kHz, ±2.5 MHz, all captured bins, and 0.5×/2× floor
   estimates expose its sensitivity. It is **not** a stable sole basis for an
   absolute air-interface bandwidth claim.

| REDS pixel rate (kSPS) | Measured IF (kHz) | Baseband modulation OBW90 (kHz) | Baseband modulation OBW95 (kHz) | Baseband modulation OBW99 (kHz) |
|---:|---:|---:|---:|---:|
| 100 | 50.05 | 15.11 | 19.83 | 66.45 |
| 200 | 100.10 | 14.83 | 19.34 | 30.47 |
| 300 | 150.15 | 14.44 | 18.29 | 27.13 |
| 400 | 199.89 | 15.44 | 18.90 | 26.73 |
| 500 | 249.94 | 15.64 | 19.86 | 27.42 |

Each entry is the median of 10 selected natural images, not 27,000 RF
captures. The corrected OBW95 of the detected modulation is about 18–20
kHz across rates under a **fixed 1 kHz central notch**. OBW99 remains much
more sensitive to the remote noise and interference tail; its apparent decline
with sampling rate is not robust evidence of bandwidth narrowing. OBW95 is
also conditional on the notch width: at 100 kSPS the 0.5/1/2/5 kHz notch
choices give 16.05/19.83/23.44/67.84 kHz medians. The calculation subtracts the measured
zero-fill PSD, thresholds residual noise, and notches ±1 kHz at baseband.
It is therefore a *defined modulation-only* bandwidth, not an absolute
standard OBW of all transmitted RF energy. The original `iq_obw.csv`
retains carrier-inclusive and direct-floor diagnostics, including their
integration-window sensitivity; the Stage-2 CSV includes OBW95 sensitivity.

The padding-to-payload carrier-bin power ratio is about 0.9–1.0 at the group
medians: protocol zero fill is **not RF silence**. The 35 kHz cutoff is the
fixed *digital receiver filter* setting, not a measured on-air OBW. All raw
IQ observations are limited to the 5 MSPS sampled band, approximately
±2.5 MHz around the recorded 405 MHz receive center. No claim is made about
harmonics or images outside that band.

Figures, regenerated with baseband modulation PSD and OBW95 where relevant:
`07_same_reds_frame_psd`, `08_ten_reds_obw_distribution`,
`09_obw_vs_sampling_rate`, `10_obw_per_sampling_rate`,
`11_natural_vs_random_pixels`, `12_analog_frame_spectrogram`,
`13_bandwidth_time_product`.

## C. Fixed-number test patterns

The five patterns are paired strictly by number 0001–0005, one capture per
rate and pattern. The 25 individual results are in `pattern_metrics.csv`;
`14_test_pattern_distortion` provides a compact figure.

| Pattern | 100 kSPS observation | 500 kSPS observation |
|---|---:|---:|
| Flat gray: mean received level | 128.90 | 130.60 |
| Flat gray: error variance (gray²) | 54.02 | 42.03 |
| Horizontal gradient: fitted slope | 1.007 | 0.994 |
| Vertical stripes: plateau contrast / 255 | 0.871 | 0.189 |
| Checkerboard: horizontal-edge gradient ratio | 0.880 | 0.476 |
| Checkerboard: vertical-edge gradient ratio | 0.203 | 0.039 |
| Random gray: input-output correlation | 0.584 | 0.193 |
| Random gray: adjacent-pixel difference energy ratio | 0.0415 | 0.00054 |

Flat-field row-band amplitude (95th minus 5th percentile of row means) is
about 4.7–6.5 gray levels across the five rates, including **6.3** in the
reacquired 200 kSPS flat field. Its pixel-error horizontal lag-one
correlation is **0.84**. A flat input therefore still leaves
spatially structured receive error, but the earlier 46.5-level row-band
outlier does not recur. The horizontal gradient remains nearly
linear at all five rates; the new 200 kSPS gradient has fitted slope
**1.017** and PSNR **29.35 dB**. Vertical
stripe plateau contrast falls greatly; the reported edge-width estimator is
local to each observed transition and is non-monotone when the stripe no
longer reaches full contrast, so it should not be interpreted as a hardware
rise-time estimate. Checkerboard vertical-edge retention is much lower than
horizontal-edge retention, consistent with scan-direction dependence; odd
and even row MAEs are close. Random pixel detail is strongly smoothed.
With only one successful capture per cell, these pattern results do not have
independent-trial uncertainty estimates.

## D. Frame rate, time and frequency resources

The protocol sends 76,800 image-pixel slots, then accounting for header,
calibration, guards and 12 Barker-7 markers, has 78,688 to 86,240 content
slots depending on rate. It always occupies **100,000 transmitted byte
slots** per full frame. Therefore nominal frame periods are exactly
1, 0.5, 1/3, 0.25 and 0.2 s; the nominal 1–5 fps values are protocol
rates, not measured delivery rates. The 35 kHz receive filter remains fixed.

| Rate (kSPS) | Image-pixel time (s) | Content time (s) | Full frame (s) | Baseband payload modulation OBW95 (kHz) | Full-frame excess modulation OBW95 (kHz) | Mean PSNR (dB) | Mean SSIM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.7680 | 0.7869 | 1.0000 | 19.83 | 18.26 | 23.61 | 0.682 |
| 200 | 0.3840 | 0.4029 | 0.5000 | 19.34 | 17.37 | 21.38 | 0.553 |
| 300 | 0.2560 | 0.2749 | 0.3333 | 18.29 | 16.72 | 20.35 | 0.486 |
| 400 | 0.1920 | 0.2109 | 0.2500 | 18.90 | 16.80 | 19.64 | 0.439 |
| 500 | 0.1536 | 0.1725 | 0.2000 | 19.86 | 17.12 | 19.17 | 0.411 |

The bandwidth columns come from the selected IQ batch, while PSNR/SSIM
come from the separate full REDS batch. In particular, the reacquired
200 kSPS IQ and the unchanged full REDS images were **not simultaneous**;
this table is resource accounting across datasets, not a per-frame
bandwidth–quality causal measurement.

`rate_bandwidth_quality.csv` and Stage-2
`baseband_rate_quality_resource.csv` contain median PSNR, P5 PSNR, zero-fill
time, corrected payload/content/full modulation OBW95 and their duration
products. The content and full-frame numbers are positive spectral excess
relative to zero fill; they exclude the intentionally persistent IF tone and
do not measure absolute RF occupancy. At 100/500 kSPS, payload modulation
OBW95×pixel duration is approximately **15.23/3.05 kHz·s**; full-frame
excess modulation OBW95×protocol duration is **18.26/3.42 kHz·s**. These
conditional measurements do not establish channel capacity or usable
throughput. For a specified
wideband channel width `W`, occupancy fraction would be
`sum(B_i × T_i) / (W × sum(T_i))`; no such channel width or measured digital
keyframe bandwidth/duration is supplied, so no numeric wideband occupancy
or hybrid gain is asserted. [`resource_accounting.py`](analysis/resource_accounting.py)
provides the GOP=17 interface for future **measured** digital inputs.

## E. Neural recovery evaluation readiness

No hybrid recovery model, training script, split manifest or compatible
weight file was found in this repository. A shallow search of nearby Downloads
directories also found none. Thus no weight compatibility check or inference result is reported,
and no training was started. [`reds_gop_dataset.py`](analysis/reds_gop_dataset.py)
provides lazy real-reception 17-frame GOPs for every rate, with a scene-level
216/27/27 train/validation/test split across the 270 scenes. Every rate of a
given scene stays in one split. A default non-overlapping 17-frame stride
yields 5,400/675/675 GOP samples; the last 15 frames per scene remain unused
at that stride. The returned `ideal_digital_keyframe` is explicitly the GT
keyframe, an **ideal digital keyframe condition**, not a received digital
wireless frame. The interface can be adapted to a model once its code and
weights are supplied.

## Evidence boundary

**Established by the available measurements:** quality degrades across the
five successful-frame sets as pixel rate increases; detailed patterns and
the full REDS spatial decomposition show a larger relative loss of fine
texture than coarse structure; time differences are less faithfully
preserved; the padding period retains RF energy; historical carrier offsets
vary by capture batch.

**Research hypotheses with physical motivation:** an accurately received
digital keyframe might supply texture and temporal context missing from a
faster analog non-keyframe, and a neural model might exploit that complement.
The present analog data identify a plausible motivation for such a design,
but cannot measure its gain.

**Unsupported with current data:** overall wireless frame-loss rate,
false-rejection rate, superiority of analog reliability to digital,
measured digital-keyframe quality or bandwidth, hybrid system spectral
efficiency or visual gain, trained-model recovery performance, and a unique
hardware-module attribution of the analog distortion. All stored images and
IQ windows correspond to frames that the existing receiver saved after
successful decoding; no continuous failure log or digital-link dataset is
available here.
