# Existing analog v2 data analysis

Run from repository root with Python 3, NumPy, Pillow, pandas and Matplotlib:

```bash
python3 analysis/analog_data_analysis.py --smoke
python3 analysis/iq_spectrum.py --smoke
python3 analysis/analog_data_analysis.py --all
python3 analysis/iq_spectrum.py
python3 analysis/pattern_analysis.py
MPLCONFIGDIR=/tmp/mpl-wireless-cam python3 analysis/summarize_and_plot.py
```

All scripts read `receivedImage/` and write under `analysis/results/`. The
full per-frame CSV contains all 135,000 image pairs; each IQ PSD is retained
as a compressed NPZ with the common frequency grid. The figure source tables
are CSV or NPZ in the same result directory. Figure exports have PDF, SVG and
PNG forms. No receiver is run or changed.

`RealAnalogREDSGOP` in `reds_gop_dataset.py` returns 17-frame NumPy tensors.
The `ideal_digital_keyframe` field is GT and is explicitly an ideal keyframe
condition. No measured digital keyframe is present. Scene IDs are partitioned
once across all five rates, preventing scene leakage.

See `../ANALOG_DATA_ANALYSIS_REPORT.md` for definitions, interpretation and
limitations. These results are analyses of successful decoded frames only.

## Stage 2

The second-stage scripts read the same stored data and the Stage-1 PSD NPZs.
They write only under `analysis/results/stage2/`:

```bash
python3 analysis/stage2_spatial.py --smoke
python3 analysis/stage2_iq_reference.py --smoke
python3 analysis/stage2_fusion.py --smoke
python3 analysis/stage2_spatial.py
python3 analysis/stage2_iq_reference.py
python3 analysis/stage2_iq_post.py
python3 analysis/stage2_baseband_bandwidth.py
python3 analysis/stage2_fusion.py
python3 analysis/stage2_fusion_post.py
python3 analysis/stage2_dataset_audit.py
MPLCONFIGDIR=/tmp/mpl-wireless-cam python3 analysis/stage2_summarize_plot.py
```

Stage-2 fusion SSIM uses **8×8 nonoverlapping local windows** for the four
baselines; its values are comparable to each other, while Stage-1 SSIM uses
7×7 sliding windows. The motion baseline estimates one translation from the
GT keyframe and the current *received* analog frame. Current-frame GT is
used solely for scoring. `ANALOG_ANALYSIS_STAGE2_REPORT.md` documents the
frequency bins, simulation reference, IQ thresholds and statistical limits.
The bandwidth analysis re-centers each raw-IQ Welch PSD by its *measured*
intermediate frequency. It removes the deliberately inserted IF line and
reports detected baseband modulation OBW90/95/99, with OBW95 used for the
main figures and resource table. `baseband_modulation_bandwidth.csv` and
`baseband_psd_npz/` retain all 75 IQ results and the sensitivity sweeps.
The 35 kHz receive filter is not changed or applied to these saved IQ data.

## Stage 3: distortion and equivalent-link identification

Stage 3 uses only the saved BMP/GT/JSON pairs and 75 FC32 windows. The scripts
write under `analysis/results/stage3/`; smoke output goes to
`analysis/results/stage3_smoke/`. They do not run or change the receiver,
decoder, transmitter, or 35 kHz filter. Run in this order:

```bash
python3 analysis/stage3_image.py --smoke
python3 analysis/stage3_image.py
python3 analysis/stage3_scene_units.py
python3 analysis/stage3_iq.py --smoke
python3 analysis/stage3_iq.py
python3 analysis/stage3_iq_step_post.py
python3 analysis/stage3_models.py --smoke
python3 analysis/stage3_models.py
python3 analysis/stage3_model_uncertainty.py
python3 analysis/stage3_iq_models.py --smoke
python3 analysis/stage3_iq_models.py
python3 analysis/stage3_pattern_models.py --smoke
python3 analysis/stage3_pattern_models.py
python3 analysis/stage3_noise_model_validation.py
MPLCONFIGDIR=/tmp/mpl-wireless-cam python3 analysis/stage3_summarize_plot.py
```

`stage3_image.py` streams all 135,000 image pairs and JSON files; it does not
save per-pixel records. The 256×256 conditional gray counts and error
histograms are sufficient statistics. Its 1–64-pixel lag diagnostics sample
every 25th frame and every 32nd eligible within-row pixel; 2D error ACF/PSD
uses one frame per original scene. Temporal error correlation uses a fixed
one-in-eight grid of image pixels within each 100-frame scene. Separate
`stage3_scene_units.py` supplies video-level bootstrap units and source
autocorrelation controls.

IQ analysis uses measured, acquisition-specific IF frequencies confirmed in
Stage 2. Offline frequency removal, sample alignment and per-capture known
calibration normalization are **identification operations**, not receive-chain
changes. IQ amplitudes are arbitrary USRP units. A single flat-pattern IQ
window per rate provides the long constant-level noise trace; Allan phase-rate
deviation uses only averaging times supported by its 8 ms segment.
`noise_spectrum_*ksps.npz` also contains the flat-pattern amplitude-residual,
phase-residual, and phase-increment histograms with their bin edges.

Saved-BMP model training uses 216 REDS scenes, tap selection uses 27 disjoint
validation scenes, and final tests use 27 disjoint scenes. Random-pattern IQ
and BMP FIR models use the first 120 rows for identification, the remaining
120 rows for tap selection, and independent pattern/REDS IQ acquisitions for
cross-capture validation. The correlated-residual model conditions on an
already observed current-frame previous pixel and previous received frame;
its error must not be read as autonomous prediction or recovery performance.

`calibration_statistics.csv` includes `cal_change_rms`, the raw difference of
absolute phase curves. Since frame-wide phase references are arbitrary, use
the level-0-anchored `calibration_shape_change.csv` and
`cal_shape_change_rms` columns in the summary tables for temporal claims.
This large per-frame table is generated locally; it is omitted from the
GitHub artifact set. `stage3_summarize_plot.py` reads either CSV or CSV.gz.
See `../ANALOG_ANALYSIS_STAGE3_REPORT.md` for definitions and limits.

## Stage 4: sample-level IQ dynamics and piecewise Barker timing

Stage 4 reads only existing pre-filter 5 MSPS FC32, saved BMP/GT/JSON, and the
Stage-3 model coefficients. It writes to `analysis/results/stage4/`; the IQ
smoke run writes to `analysis/results/stage4_smoke/`. It never invokes the
online receiver or its 35 kHz low-pass, re-decodes images, or trains a network.
Run in order:

```bash
python3 analysis/stage4_iq.py --smoke
python3 analysis/stage4_iq.py
python3 analysis/stage4_timing_sensitivity.py
python3 analysis/stage4_iq_recheck.py
python3 analysis/stage4_ct_models.py
OPENBLAS_NUM_THREADS=1 python3 analysis/stage4_bmp.py --smoke
OPENBLAS_NUM_THREADS=1 python3 analysis/stage4_bmp.py
MPLCONFIGDIR=/tmp/mpl-wireless-cam python3 analysis/stage4_summarize_plot.py
```

Each IQ capture uses its own Stage-2 measured carrier estimate and Stage-3
zero-fill frequency refinement. `stage4_iq.baseband` applies the complex
exponential at the original 5 MSPS rate **before** phase extraction or event
averaging. The 5-us centered box average is used only to locate Barker rising
edge crossings; no analysis filter is applied to the response or flat-noise
samples. `timing_smoothing_sensitivity.csv` compares 0.2-, 5-, and 10-us
timing boxes. The raw-IQ steps use 160-us Barker chips and a ±140-us event
window, excluding the adjacent transition. Missing settling times are
censored by this finite window.
The IF phase comparison plot reconstructs its IF rotation from the extracted
baseband phase plus the per-file estimated IF; no phase is extracted from raw
IQ before DDC.

The original single-scale Stage-3 IQ sampling has large late-frame errors in
some captures. Stage-4 corrected marker and IQ-model results are written as
separate files; Stage-3 results are retained. The 12 markers per capture are
independently detected, and each adjacent pair supplies one timing segment.
Captured IQ amplitude is in arbitrary USRP units, not RF power. The flat
pattern has one capture per rate; its 12 groups are repeated intervals within
that capture, not 12 independent wireless experiments.

Saved-BMP group-continuous FIRs use all 216 training scenes; 27 validation
and 27 test scenes remain disjoint. Natural-edge models condition on GT gray
endpoint bins, signed direction, transition span and plateau length, with
fallbacks for sparse strata learned only from training scenes. The independent
test units are original REDS scenes, plus two separate test-pattern captures
per rate. All models are GT-conditioned offline diagnostics. See
`../ANALOG_ANALYSIS_STAGE4_REPORT.md` for results and limitations.

## Stage 5: receiver-centered spur and final dynamics audit

Stage 5 reads only the existing 75 pre-filter 5 MSPS FC32 captures, saved
BMP/GT/JSON, and Stage-4 timing, step and group-continuous FIR results. It
writes new data to `analysis/results/stage5/`, with a separate
`analysis/results/stage5_smoke/` for the model smoke run. Run:

```bash
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_spur.py --smoke
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_spur.py
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_steps.py
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_spur_subtract.py
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_models.py --smoke
OPENBLAS_NUM_THREADS=1 python3 analysis/stage5_models.py
python3 analysis/stage5_quality_assoc.py
MPLCONFIGDIR=/tmp/mpl-stage5 python3 analysis/stage5_plot.py
```

The IQ audit uses a **two-sided complex** 65,536-point Hann Welch PSD for all
75 acquisitions, plus full group-window FFTs for the five flat-gray files.
Zero padding interpolates group peaks but does not improve their Rayleigh
resolution. Its fixed receiver-coordinate feature is a spectral bump rather
than a proven phase-stable sinusoid. The optional subtraction fits a complex
tone on one flat-group interval and evaluates held-out samples or nearby
Barker edges. It is an offline diagnostic, never an online receiver setting.

Step-method confidence intervals resample the 15 independent IQ captures per
rate, with rising and falling events paired within captures. The group-FIR
uncertainty resamples 216 training video scenes, using the same scene indices
across five rates. GT-only edge screening is evaluated on the pre-existing 27
independent test scenes and two independent test-pattern captures per rate;
the directional model itself remains learned from Stage-4 training scenes.
See `../ANALOG_ANALYSIS_STAGE5_REPORT.md` for definitions and limitations.

## Reacquired 200 kSPS IQ (2026-12-01)

The 10 selected REDS and five test-pattern IQ/BMP/JSON triplets at 200 kSPS
were replaced by new captures. Run the read-only integrity and GT-order
audit first; it writes SHA-256 hashes and pairing checks to
`analysis/results/reacquired_200_iq_manifest.csv`:

```bash
python3 analysis/reacquired_200_iq_audit.py
```

Then rerun the IQ-dependent stages in order: Stage 1 `iq_spectrum.py`,
`pattern_analysis.py`, `summarize_and_plot.py`; Stage 2
`stage2_iq_reference.py`, `stage2_baseband_bandwidth.py`, `stage2_iq_post.py`,
`stage2_summarize_plot.py`; Stage 3 `stage3_iq.py`,
`stage3_iq_step_post.py`, `stage3_iq_models.py`, `stage3_pattern_models.py`,
`stage3_summarize_plot.py`; Stage 4 `stage4_iq.py`,
`stage4_timing_sensitivity.py`, `stage4_iq_recheck.py`, `stage4_bmp.py`,
`stage4_summarize_plot.py`; Stage 5 `stage5_spur.py`, `stage5_steps.py`,
`stage5_spur_subtract.py`, `stage5_models.py`, `stage5_quality_assoc.py`,
`stage5_plot.py`. Plot scripts use the `MPLCONFIGDIR` setting shown above.
All 75 IQ records are processed so cross-rate figures and summaries remain
consistent. The full `receive_REDS` image set and its Stage 2 spatial and
fusion results, Stage 3 full-frame pixel statistics, and Stage 4/5 saved-BMP
FIR parameters do not depend on these replacement captures and were retained.

Current 200 kSPS REDS and test-pattern IFs are both near **100 kHz**. The
former REDS 20 kHz IF and inferred −26 kHz downconverted spur apply only to
the superseded IQ batch. The current receiver-centered spur is near −6.1 kHz,
so after DDC it is near −106 kHz for either 200 kSPS subset, outside the
nominal 35 kHz baseband low-pass range. The raw captures themselves were not
altered, and no receive images were regenerated.

## GitHub artifact scope

The repository contains the reports, all figure exports (PNG/PDF/SVG),
compact aggregate tables, selected model/spectrum artifacts, and the
200 kSPS capture manifest. Raw IQ/images, smoke output, full per-frame
CSV tables, and per-capture PSD arrays remain local generated data because
of their size. Run the commands above with the original `receivedImage/`
dataset to regenerate the complete `analysis/results/` tree.
