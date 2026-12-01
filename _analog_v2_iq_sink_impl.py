"""Analog v2 receiver that saves each decoded image with its raw RX IQ."""

import json
import math
from pathlib import Path

import numpy as np
from gnuradio import gr
from PIL import Image
from PyQt5 import QtWidgets

from _analog_v2_sink_impl import _ImagePreview
from analog_v2_protocol import FRAME_BYTES
from pm_rx_analog_v2 import (
    AnalogV2Decoder, InvalidFrame, NeedMoreData, FS_IQ,
)


class _LocatedDecoder(AnalogV2Decoder):
    """Report absolute phase-stream sample positions without changing v2 DSP."""

    def __init__(self, on_located_frame, **kwargs):
        self._buffer_origin = 0
        super().__init__(on_located_frame, **kwargs)

    def feed(self, samples):
        values = np.asarray(samples, dtype=np.float32)
        if not len(values):
            return
        self.buffer = np.concatenate((self.buffer, values))
        while True:
            if not self.locked:
                before = len(self.buffer)
                found = self._search()
                self._buffer_origin += before - len(self.buffer)
                if not found:
                    break
            try:
                image, meta, used = self._decode_frame()
            except NeedMoreData:
                break
            except InvalidFrame as exc:
                self.rejected += 1
                print(f"[analog v2 IQ] rejected candidate: {exc}", flush=True)
                self.buffer = self.buffer[self.chip_samples:]
                self._buffer_origin += self.chip_samples
                self.locked = False
                continue
            self.on_frame(image, meta, self._buffer_origin, self._buffer_origin + used)
            self.frames += 1
            self.buffer = self.buffer[used:]
            self._buffer_origin += used
            self.locked = False


class _IQHistory:
    """Bounded raw complex64 history indexed by samples since RX startup."""

    def __init__(self, capacity):
        self.data = np.empty(int(capacity), dtype=np.complex64)
        self.total = 0

    @property
    def oldest(self):
        return max(0, self.total - len(self.data))

    def append(self, values):
        values = np.asarray(values, dtype=np.complex64)
        n = len(values)
        if n > len(self.data):
            raise RuntimeError("IQ scheduler chunk exceeds capture history")
        at = self.total % len(self.data)
        first = min(n, len(self.data) - at)
        self.data[at:at + first] = values[:first]
        self.data[:n - first] = values[first:]
        self.total += n

    def get(self, start, end):
        if start < self.oldest or end > self.total or end < start:
            raise RuntimeError(f"IQ window [{start}, {end}) unavailable; "
                               f"history is [{self.oldest}, {self.total})")
        n = end - start
        at = start % len(self.data)
        first = min(n, len(self.data) - at)
        result = np.empty(n, dtype=np.complex64)
        result[:first] = self.data[at:at + first]
        result[first:] = self.data[:n - first]
        return result


class analog_v2_iq_image_sink(gr.basic_block):
    """Two inputs: raw 5 MSPS IQ and v2 phase; one diagnostic phase output."""

    def __init__(self, output_dir="receivedImage/V2_IQ", display=True,
                 frame_threshold=0.82, row_threshold=0.72,
                 search_window=120, rise_us=40.0, fall_us=65.0,
                 pixel_rate=100_000, iq_guard_ms=2.0,
                 rx_center_hz=405e6):
        gr.basic_block.__init__(self, name="Analog V2 Image and IQ Sink",
                                in_sig=[np.complex64, np.float32],
                                out_sig=[np.float32])
        self.pixel_rate = int(pixel_rate)
        self.phase_rate = self.pixel_rate * 5
        self.iq_rate = FS_IQ
        self.rx_center_hz = float(rx_center_hz)
        self.ratio = self.iq_rate / self.phase_rate
        self.guard = int(round(float(iq_guard_ms) * 1e-3 * self.iq_rate))
        self.frame_iq_samples = int(round(FRAME_BYTES * self.iq_rate / self.pixel_rate))
        self.history = _IQHistory(2 * self.frame_iq_samples + 4 * self.guard)
        self.phase_total = 0
        self.pending = []
        output = Path(output_dir)
        if not output.is_absolute():
            output = Path(__file__).resolve().parent / output
        output.mkdir(parents=True, exist_ok=True)
        self.output = output
        existing = []
        for path in output.glob("received_analog_v2_*"):
            stem = path.stem
            if stem.startswith("received_analog_v2_"):
                suffix = stem[len("received_analog_v2_"):]
                if suffix.isdecimal():
                    existing.append(int(suffix))
        self.next_index = max(existing, default=-1) + 1
        self._preview = (_ImagePreview() if display and
                         QtWidgets.QApplication.instance() is not None else None)
        self.decoder = _LocatedDecoder(
            self._on_frame, frame_threshold=frame_threshold,
            row_threshold=row_threshold, search_window=search_window,
            rise_us=rise_us, fall_us=fall_us, pixel_rate=self.pixel_rate)
        self._frequency_offset_hz = 1.49
        self._correction_phase = 0.0
        self._previous_raw = None
        self._previous_unwrapped = None
        self._display_reference = None
        self._pending_rebase = False
        self._has_frame_estimate = False
        print(f"[analog v2 IQ] pixel_rate={self.pixel_rate} IQ={self.iq_rate} "
              f"output={output} guard={self.guard} samples", flush=True)

    def _on_frame(self, image, metadata, phase_start, phase_end):
        self._frequency_offset_hz = float(metadata["frequency_offset_hz"])
        if not self._has_frame_estimate:
            self._pending_rebase = True
            self._has_frame_estimate = True
        if self._preview is not None:
            self._preview.updated.emit(image.tobytes())
        estimated_header = int(round(phase_start * self.ratio))
        iq_start = max(0, estimated_header - self.guard)
        iq_end = estimated_header + self.frame_iq_samples + self.guard
        metadata = dict(metadata)
        metadata["iq_capture"] = {
            "format": "interleaved complex64 little-endian (fc32)",
            "sample_rate_hz": self.iq_rate,
            "rx_center_frequency_hz": self.rx_center_hz,
            "sample_index_start": iq_start,
            "sample_index_end_exclusive": iq_end,
            "estimated_header_sample_index": estimated_header,
            "estimated_header_offset_in_file": estimated_header - iq_start,
            "phase_header_sample_index": phase_start,
            "phase_content_end_sample_index": phase_end,
            "boundary_guard_samples": self.guard,
            "nominal_frame_samples": self.frame_iq_samples,
            "window_complete": True,
            "note": "Header location is rate-mapped from the phase stream; the guard covers filter delay and timing uncertainty.",
        }
        self.pending.append((image, metadata, iq_start, iq_end))

    def _save(self, image, metadata, iq):
        while True:
            stem = f"received_analog_v2_{self.next_index:04d}"
            paths = [self.output / f"{stem}.{ext}" for ext in ("bmp", "json", "fc32")]
            if not any(p.exists() for p in paths):
                break
            self.next_index += 1
        bmp, info, raw = paths
        try:
            with raw.open("xb") as handle:
                iq.astype("<c8", copy=False).tofile(handle)
            with bmp.open("xb") as handle:
                Image.fromarray(image, mode="L").save(handle, format="BMP")
            with info.open("x") as handle:
                json.dump(metadata, handle, indent=2)
                handle.write("\n")
        except Exception:
            for path in paths:
                path.unlink(missing_ok=True)
            raise
        print(f"[analog v2 IQ] saved {stem}: {len(iq)} IQ samples, "
              f"pilot min={min(metadata['pilot_correlations']):.3f}", flush=True)
        self.next_index += 1

    def _flush(self):
        while self.pending and self.pending[0][3] <= self.history.total:
            image, metadata, start, end = self.pending.pop(0)
            self._save(image, metadata, self.history.get(start, end))
        if self.pending and self.pending[0][2] < self.history.oldest:
            raise RuntimeError("IQ history overrun before decoded frame could be saved")

    def _diagnostic(self, raw):
        unwrapped = np.unwrap(np.asarray(raw, dtype=np.float64))
        if self._previous_raw is not None:
            step = (raw[0] - self._previous_raw + np.pi) % (2 * np.pi) - np.pi
            unwrapped += self._previous_unwrapped + step - unwrapped[0]
        self._previous_raw = raw[-1]
        self._previous_unwrapped = unwrapped[-1]
        radians_per_sample = 2 * np.pi * self._frequency_offset_hz / self.phase_rate
        corrected = unwrapped - (self._correction_phase +
                                 radians_per_sample * np.arange(len(raw)))
        self._correction_phase += radians_per_sample * len(raw)
        if self._display_reference is None or self._pending_rebase:
            self._display_reference = corrected[0]
            self._pending_rebase = False
        relative = corrected - self._display_reference
        return ((relative + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)

    def general_work(self, input_items, output_items):
        iq = input_items[0]
        phase = input_items[1]
        # Keep the raw branch no more than one frame ahead of the decoder.
        # This bounds history use even when GNU Radio schedules branches unevenly.
        iq_ahead_limit = int(self.phase_total * self.ratio) + self.frame_iq_samples + 2 * self.guard
        n_iq = min(len(iq), max(0, iq_ahead_limit - self.history.total))
        if n_iq:
            self.history.append(iq[:n_iq])
            self.consume(0, n_iq)
        # The two branches can be scheduled independently.  Decode only phase
        # samples whose corresponding raw IQ has already entered the history.
        allowed = max(0, int(math.floor(self.history.total / self.ratio)) - self.phase_total)
        n = min(len(phase), len(output_items[0]), allowed)
        if n:
            values = phase[:n]
            self.decoder.feed(values)
            output_items[0][:n] = self._diagnostic(values)
            self.phase_total += n
            self.consume(1, n)
        self._flush()
        return n

    def stop(self):
        # A user may stop during the final frame's zero fill.  The image has
        # already decoded, so preserve its available IQ and mark the shorter
        # window explicitly instead of silently losing that image.
        self._flush()
        for image, metadata, start, planned_end in self.pending:
            end = min(planned_end, self.history.total)
            if start < self.history.oldest or end <= start:
                raise RuntimeError("Decoded image's IQ was lost before stop")
            metadata["iq_capture"]["sample_index_end_exclusive"] = end
            metadata["iq_capture"]["window_complete"] = False
            self._save(image, metadata, self.history.get(start, end))
        self.pending.clear()
        if self._preview is not None:
            self._preview.widget.close()
        return True
