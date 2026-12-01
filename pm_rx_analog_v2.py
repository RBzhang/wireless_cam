#!/usr/bin/env python3
"""Analog PM image receiver with frame and twenty-row pilot synchronization.

Use the gnuradio310 environment.  This is a separate receiver for the v2
on-air format in analog_v2_protocol.py.  Its USRP TX branch is the same
single CW exciter used by pm_rx_digital.grc; the external backscatter board
still supplies the image phase modulation.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

from analog_v2_protocol import (
    BARKER13, BARKER7, CAL_LEVELS, GROUPS, GROUP_PIXELS,
    FRAME_BYTES, HEIGHT, PIXEL_RATE, PIXEL_RATES, ROWS_PER_GROUP,
    SAMPLES_PER_PIXEL, WIDTH, chip_pixels_for_rate, frame_content_byte_count,
)

FS_IQ = 5_000_000


def shaped_marker(code, rise_us=40.0, fall_us=65.0, pixel_rate=PIXEL_RATE):
    """Expected received phase shape, based on the 400 MHz square-wave test."""
    chip_samples = chip_pixels_for_rate(pixel_rate) * SAMPLES_PER_PIXEL
    phase_sample_rate = pixel_rate * SAMPLES_PER_PIXEL
    target = np.repeat(np.asarray(code) > 0, chip_samples).astype(float)
    result = np.empty_like(target)
    result[0] = target[0]
    rise_tau = rise_us * 1e-6 * phase_sample_rate / math.log(9)
    fall_tau = fall_us * 1e-6 * phase_sample_rate / math.log(9)
    for i in range(1, len(target)):
        tau = rise_tau if target[i] > result[i - 1] else fall_tau
        result[i] = result[i - 1] + (target[i] - result[i - 1]) * (1 - math.exp(-1 / max(tau, 1e-6)))
    return result


class NeedMoreData(Exception):
    pass


class InvalidFrame(Exception):
    pass


class AnalogV2Decoder:
    """Incremental decoder with five phase samples per transmitted pixel."""

    def __init__(self, on_frame, frame_threshold=0.82, row_threshold=0.72,
                 search_window=120, rise_us=40.0, fall_us=65.0,
                 pixel_rate=PIXEL_RATE):
        self.on_frame = on_frame
        self.pixel_rate = int(pixel_rate)
        self.chip_pixels = chip_pixels_for_rate(self.pixel_rate)
        self.phase_sample_rate = self.pixel_rate * SAMPLES_PER_PIXEL
        self.chip_samples = self.chip_pixels * SAMPLES_PER_PIXEL
        self.header_samples = len(BARKER13) * self.chip_samples
        self.pilot_samples = len(BARKER7) * self.chip_samples
        self.pilot_pixels = len(BARKER7) * self.chip_pixels
        self.cal_samples = len(CAL_LEVELS) * self.chip_samples
        self.nominal_frame_samples = frame_content_byte_count(self.pixel_rate) * SAMPLES_PER_PIXEL
        self.frame_margin_samples = int(.004 * self.phase_sample_rate)
        self.frame_threshold = frame_threshold
        self.row_threshold = row_threshold
        # The GRC setting is expressed in 100 kSPS-equivalent samples.
        self.search_window = int(round(search_window * self.pixel_rate / PIXEL_RATE))
        self.header = shaped_marker(BARKER13, rise_us, fall_us, self.pixel_rate)
        self.pilot = shaped_marker(BARKER7, rise_us, fall_us, self.pixel_rate)
        self.buffer = np.empty(0, dtype=np.float32)
        self.locked = False
        self.frames = 0
        self.rejected = 0

    def _scores(self, data, template):
        """Correlate after repairing pi steps inside a Barker marker."""
        n = len(template)
        if len(data) < n:
            return np.empty(0, dtype=float)
        trend = np.arange(n, dtype=float) - (n - 1) / 2
        trend_energy = np.dot(trend, trend)
        temp = template.astype(float) - np.mean(template)
        temp -= np.dot(temp, trend) / trend_energy * trend
        temp_energy = np.dot(temp, temp)
        x = np.unwrap(np.asarray(data, dtype=float))
        # A phase step inside the marker otherwise lowers a genuine Barker
        # correlation before the full-frame correction can run.
        self._correct_phase_steps(x)
        proj = fftconvolve(x, temp[::-1], mode="valid")
        slope = fftconvolve(x, trend[::-1], mode="valid")
        cs = np.r_[0., np.cumsum(x)]
        cq = np.r_[0., np.cumsum(x * x)]
        sums = cs[n:] - cs[:-n]
        energy = cq[n:] - cq[:-n] - sums * sums / n - slope * slope / trend_energy
        scores = proj / np.sqrt(np.maximum(energy * temp_energy, 1e-12))
        # A pure linear phase ramp in the zero-fill segment has no marker
        # energy.  The normalized ratio is otherwise unstable after trend
        # removal and can produce false Barker detections.
        scores[energy < n * .015 ** 2] = 0.
        return scores

    def _search(self):
        n = len(self.header)
        while len(self.buffer) >= n:
            # Check every possible start, including across long zero-fill runs.
            # Discard only positions actually scored; retain n-1 samples for
            # a header that may straddle the next input chunk.
            end = min(len(self.buffer), n + 16_384)
            scores = self._scores(self.buffer[:end], self.header)
            candidates = np.flatnonzero(scores >= self.frame_threshold)
            if len(candidates):
                # Earliest qualified local peak, not the strongest match in
                # an arbitrary scheduler chunk.
                runs = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
                first = runs[0]
                start = int(first[np.argmax(scores[first])])
                self.buffer = self.buffer[start:]
                self.locked = True
                return True
            self.buffer = self.buffer[end - n + 1:]
        return False

    def _pilot_near(self, expected):
        lo = max(0, int(round(expected)) - self.search_window)
        hi = int(round(expected)) + self.search_window
        available_hi = min(hi, len(self.buffer) - self.pilot_samples)
        if available_hi < lo:
            raise NeedMoreData
        scores = self._scores(self.buffer[lo:available_hi + self.pilot_samples], self.pilot)
        best = int(np.argmax(scores))
        if scores[best] < self.row_threshold:
            if available_hi < hi:
                raise NeedMoreData
            raise InvalidFrame(f"row marker correlation {scores[best]:.3f} < {self.row_threshold:.3f}")
        return lo + best, float(scores[best])

    def _levels_from_marker(self, phase, start, code):
        chip = self.chip_samples
        means = []
        for i in range(len(code)):
            a = start + i * chip + int(.65 * chip)
            b = start + i * chip + int(.9 * chip)
            means.append(float(np.mean(phase[a:b])))
        means = np.asarray(means)
        return float(np.median(means[np.asarray(code) < 0])), float(np.median(means[np.asarray(code) > 0]))

    def _marker_baseline(self, phase, start, code):
        """Midpoint phase at a marker center, independent of its bit pattern."""
        chip = self.chip_samples
        centers = start + (np.arange(len(code)) + .775) * chip
        levels = np.array([
            np.mean(phase[start + i * chip + int(.65 * chip):
                          start + i * chip + int(.9 * chip)])
            for i in range(len(code))
        ])
        center = float(np.mean(centers))
        design = np.column_stack((np.ones(len(code)),
                                  (centers - center) / self.phase_sample_rate,
                                  np.asarray(code, dtype=float)))
        intercept = np.linalg.lstsq(design, levels, rcond=None)[0][0]
        return center, float(intercept)

    def _correct_phase_steps(self, phase):
        """Remove persistent pi jumps and smooth 2*pi slips from phase."""
        differences = np.diff(phase)
        candidates = np.flatnonzero(np.abs(differences) > 1.0)
        span = max(32, int(round(64e-6 * self.phase_sample_rate)))
        guard = max(4, span // 8)
        join_gap = max(8, int(round(20e-6 * self.phase_sample_rate)))
        groups = []
        for index in candidates:
            if not groups or index - groups[-1][-1] > join_gap:
                groups.append([int(index)])
            else:
                groups[-1].append(int(index))
        repaired = []
        for group in groups:
            first, last = group[0], group[-1]
            if first < span or last + span >= len(phase):
                continue
            before = np.median(phase[first - span:first - guard])
            after = np.median(phase[last + guard:last + span])
            jump = after - before
            turns = int(np.rint(jump / math.pi))
            if abs(turns) != 1 or abs(jump - turns * math.pi) > .8:
                continue
            phase[first + 1:] -= turns * math.pi
            if last > first:
                phase[first + 1:last + 1] = np.linspace(
                    phase[first], phase[last + 1], last - first + 2)[1:-1]
            repaired.append(first)

        # Some captures spread a full 2*pi excursion over tens of samples,
        # so no individual difference exceeds the fast detector's threshold.
        # The legitimate 0/255 phase span is below one radian; a persistent
        # change above 1.5 radians over 100 us is therefore unambiguous.
        lag = max(50, int(round(100e-6 * self.phase_sample_rate)))
        if len(phase) < 4 * lag:
            return repaired
        smooth = uniform_filter1d(phase, size=max(5, lag // 10))
        slow_candidates = np.flatnonzero(np.abs(smooth[lag:] - smooth[:-lag]) > 1.5)
        if not len(slow_candidates):
            return repaired
        runs = np.split(slow_candidates, np.flatnonzero(np.diff(slow_candidates) > 1) + 1)
        edge_threshold = .08 * 500_000 / self.phase_sample_rate
        for run in runs:
            center = int(round((run[0] + run[-1] + lag) / 2))
            if center < 2 * lag or center + 2 * lag >= len(phase):
                continue
            before = np.median(phase[center - 2 * lag:center - lag])
            after = np.median(phase[center + lag:center + 2 * lag])
            jump = after - before
            turns = int(np.rint(jump / math.pi))
            if not 1 <= abs(turns) <= 2 or abs(jump - turns * math.pi) > .8:
                continue
            lo, hi = center - lag, center + lag
            local = differences[lo:hi]
            edges = np.flatnonzero((np.abs(local) > edge_threshold) &
                                   (np.sign(local) == np.sign(turns)))
            if not len(edges):
                continue
            first, last = lo + int(edges[0]), lo + int(edges[-1])
            phase[last + 1:] -= turns * math.pi
            if last > first:
                phase[first + 1:last + 1] = np.linspace(
                    phase[first], phase[last + 1], last - first + 2)[1:-1]
            repaired.append(first)
        return repaired

    def _calibration(self, phase):
        chip = self.chip_samples
        values = []
        for i in range(len(CAL_LEVELS)):
            a = self.header_samples + i * chip + int(.65 * chip)
            b = self.header_samples + i * chip + int(.9 * chip)
            values.append(float(np.mean(phase[a:b])))
        levels = np.asarray(values)
        span = levels[-1] - levels[0]
        if abs(span) < .1:
            raise InvalidFrame("calibration 0/255 phase separation below 0.1 rad")
        normalized = (levels - levels[0]) / span
        if np.min(np.diff(normalized)) < -.06:
            raise InvalidFrame("calibration phase levels are not monotonic")
        return np.maximum.accumulate(normalized), levels.tolist()

    def _decode_frame(self):
        if len(self.buffer) < self.nominal_frame_samples - self.frame_margin_samples:
            raise NeedMoreData
        group_start = self.header_samples + self.cal_samples
        sps = float(SAMPLES_PER_PIXEL)
        timing = []
        pilot_scores = []
        pilot_offsets = []
        for group in range(GROUPS):
            group_span = self.chip_pixels + GROUP_PIXELS
            predicted = group_start + group_span * sps
            pilot_start, score = self._pilot_near(predicted)
            measured_sps = (pilot_start - group_start) / group_span
            if not 4.95 <= measured_sps <= 5.05:
                raise InvalidFrame(f"group {group} samples/pixel {measured_sps:.5f} outside limit")
            timing.append((group_start, pilot_start, measured_sps))
            pilot_scores.append(score)
            pilot_offsets.append(pilot_start - predicted)
            group_start = pilot_start + self.pilot_pixels * measured_sps
            sps = measured_sps

        end = max(int(round(group_start)), timing[-1][1] + self.pilot_samples)
        if len(self.buffer) < end:
            raise NeedMoreData
        unwrapped = np.unwrap(np.asarray(self.buffer[:end], dtype=float))
        phase_steps = self._correct_phase_steps(unwrapped)
        marker_points = [self._marker_baseline(unwrapped, p, BARKER7)
                         for _, p, _ in timing]
        marker_times = np.array([p[0] for p in marker_points])
        marker_phases = np.array([p[1] for p in marker_points])
        centered_time = (marker_times - np.mean(marker_times)) / self.phase_sample_rate
        drift_rad_per_second, phase_center = np.polyfit(centered_time, marker_phases, 1)
        frequency_offset_hz = float(drift_rad_per_second / (2 * math.pi))
        residual = marker_phases - (phase_center + drift_rad_per_second * centered_time)
        corrected = unwrapped - (drift_rad_per_second / self.phase_sample_rate) * np.arange(end)

        calibration, calib_phases = self._calibration(corrected)
        local_zero, local_full = self._levels_from_marker(corrected, 0, BARKER13)
        if abs(local_full - local_zero) < .1:
            raise InvalidFrame("frame marker has too little phase contrast")
        groups = []
        for group, (group_start, pilot_start, measured_sps) in enumerate(timing):
            if abs(local_full - local_zero) < .1:
                raise InvalidFrame(f"group {group} phase contrast below 0.1 rad")
            image_start = group_start + self.chip_pixels * measured_sps
            positions = image_start + (np.arange(GROUP_PIXELS) + .5) * measured_sps
            indices = np.floor(positions).astype(np.intp)
            if indices[-1] + 1 >= len(corrected):
                raise NeedMoreData
            fraction = positions - indices
            phase = (corrected[indices] * (1 - fraction)
                     + corrected[indices + 1] * fraction)
            normalized = (phase - local_zero) / (local_full - local_zero)
            values = np.interp(normalized, calibration, CAL_LEVELS)
            rows = np.clip(np.rint(values), 0, 255).astype(np.uint8).reshape(ROWS_PER_GROUP, WIDTH)
            rows[1::2] = rows[1::2, ::-1].copy()
            groups.append(rows)
            local_zero, local_full = self._levels_from_marker(corrected, pilot_start, BARKER7)
        image = np.concatenate(groups, axis=0)
        metadata = {
            "frame_width": WIDTH, "frame_height": HEIGHT,
            "pixel_rate_hz": self.pixel_rate,
            "phase_sample_rate_hz": self.phase_sample_rate,
            "chip_pixels": self.chip_pixels,
            "rows_per_group": ROWS_PER_GROUP,
            "group_guard_pixels": self.chip_pixels,
            "scan_order": "serpentine",
            "nominal_fps": self.pixel_rate // 100_000,
            "frame_byte_slots": FRAME_BYTES,
            "pilot_correlations": pilot_scores,
            "pilot_offsets_samples": pilot_offsets,
            "last_samples_per_pixel": sps,
            "calibration_phase_radians": calib_phases,
            "frequency_offset_hz": frequency_offset_hz,
            "frequency_fit_residual_radians": float(np.sqrt(np.mean(residual * residual))),
            "corrected_phase_step_samples": phase_steps,
        }
        return image, metadata, int(round(group_start))

    def feed(self, samples):
        values = np.asarray(samples, dtype=np.float32)
        if not len(values):
            return
        self.buffer = np.concatenate((self.buffer, values))
        while True:
            if not self.locked and not self._search():
                break
            try:
                image, meta, used = self._decode_frame()
            except NeedMoreData:
                break
            except InvalidFrame as exc:
                self.rejected += 1
                print(f"[analog v2] rejected candidate: {exc}", flush=True)
                self.buffer = self.buffer[self.chip_samples:]
                self.locked = False
                continue
            self.on_frame(image, meta)
            self.frames += 1
            self.buffer = self.buffer[used:]
            self.locked = False


class FrameWriter:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def __call__(self, image, metadata):
        stem = f"received_analog_v2_{self.count:04d}"
        path = self.output_dir / f"{stem}.bmp"
        Image.fromarray(image, mode="L").save(path)
        (self.output_dir / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        offset = metadata.get("frequency_offset_hz", 0.)
        print(f"[analog v2] saved {path}; pilot min={min(metadata['pilot_correlations']):.3f} "
              f"frequency offset={offset:+.3f} Hz "
              f"phase steps={len(metadata.get('corrected_phase_step_samples', []))}", flush=True)
        self.count += 1


def run_live(args, decoder):
    from gnuradio import analog, blocks, filter, gr, uhd
    from gnuradio.filter import firdes

    class PhaseSink(gr.sync_block):
        def __init__(self):
            gr.sync_block.__init__(self, name="Analog V2 frame decoder", in_sig=[np.float32], out_sig=[])

        def work(self, input_items, output_items):
            decoder.feed(input_items[0])
            return len(input_items[0])

    tb = gr.top_block("PM analog receiver v2", catch_exceptions=True)
    rx = uhd.usrp_source(f"addr={args.addr},recv_buff_size=24912805",
                         uhd.stream_args(cpu_format="fc32", channels=[0]))
    rx.set_subdev_spec("A:0", 0)
    rx.set_samp_rate(FS_IQ)
    rx.set_center_freq(args.rx_center_hz, 0)
    rx.set_antenna("RX2", 0)
    rx.set_bandwidth(FS_IQ, 0)
    rx.set_gain(args.rx_gain, 0)
    tx = uhd.usrp_sink(f"addr={args.addr}",
                       uhd.stream_args(cpu_format="fc32", channels=[0]), "")
    tx.set_subdev_spec("A:0", 0)
    tx.set_samp_rate(FS_IQ)
    tx.set_time_unknown_pps(uhd.time_spec(0))
    tx.set_center_freq(400e6, 0)
    tx.set_antenna("TX/RX", 0)
    tx.set_gain(args.tx_gain, 0)
    cw = analog.sig_source_c(0, analog.GR_CONST_WAVE, 0, 0, 1)
    tx_rotator = blocks.rotator_cc(2 * math.pi * args.rx_offset_hz / FS_IQ, False)
    rx_rotator = blocks.rotator_cc(-2 * math.pi * args.rx_offset_hz / FS_IQ, False)
    # Keep the phase prefilter fixed while the pixel rate changes.
    taps = firdes.low_pass(1.0, FS_IQ, 35e3, 20e3)
    predecimator = filter.fir_filter_ccf(2, taps)
    resampler = filter.rational_resampler_ccf(
        interpolation=args.pixel_rate // 50_000,
        decimation=10,
        taps=[],
        fractional_bw=0.4,
    )
    phase = blocks.complex_to_magphase(1)
    discard_magnitude = blocks.null_sink(gr.sizeof_float)
    phase_sink = PhaseSink()
    tb.connect(cw, tx_rotator, tx)
    tb.connect(rx, rx_rotator, predecimator, resampler, phase)
    tb.connect((phase, 0), discard_magnitude)
    tb.connect((phase, 1), phase_sink)
    tb.start()
    try:
        started = time.monotonic()
        while args.seconds is None or time.monotonic() - started < args.seconds:
            time.sleep(.2)
            if args.max_frames and decoder.frames >= args.max_frames:
                break
    finally:
        tb.stop()
        tb.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addr", default="192.168.10.2")
    parser.add_argument("--rx-center-hz", type=float, default=420e6)
    parser.add_argument("--rx-offset-hz", type=float, default=100e3)
    parser.add_argument("--rx-gain", type=float, default=0.0)
    parser.add_argument("--tx-gain", type=float, default=0.0)
    parser.add_argument("--pixel-rate", type=int, choices=PIXEL_RATES, default=PIXEL_RATE,
                        help="sender bytes/pixels per second; phase stream is five times this rate")
    parser.add_argument("--phase-file", help="offline float32 phase stream at 5 * --pixel-rate samples/s")
    parser.add_argument("--output-dir", default="receivedImage/v2")
    parser.add_argument("--seconds", type=float, help="stop live reception after this many seconds")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--frame-threshold", type=float, default=.82)
    parser.add_argument("--row-threshold", type=float, default=.72)
    parser.add_argument("--search-window", type=int, default=120)
    parser.add_argument("--rise-us", type=float, default=40.0)
    parser.add_argument("--fall-us", type=float, default=65.0)
    args = parser.parse_args()
    writer = FrameWriter(args.output_dir)
    decoder = AnalogV2Decoder(writer, args.frame_threshold, args.row_threshold,
                              args.search_window, args.rise_us, args.fall_us,
                              args.pixel_rate)
    if args.phase_file:
        data = np.fromfile(args.phase_file, dtype=np.float32)
        for start in range(0, len(data), 16_384):
            decoder.feed(data[start:start + 16_384])
    else:
        run_live(args, decoder)
    print(f"[analog v2] saved={decoder.frames} rejected={decoder.rejected}")


if __name__ == "__main__":
    main()
