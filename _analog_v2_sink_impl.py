"""GNU Radio sink and optional Qt preview for the analog v2 decoder."""

from pathlib import Path

import numpy as np
from gnuradio import gr
from PyQt5 import QtCore, QtGui, QtWidgets

from analog_v2_protocol import HEIGHT, WIDTH
from pm_rx_analog_v2 import AnalogV2Decoder, FrameWriter


class _ImagePreview(QtCore.QObject):
    updated = QtCore.pyqtSignal(bytes)

    def __init__(self):
        super().__init__()
        self.widget = QtWidgets.QWidget()
        self.widget.setWindowTitle("Analog V2 Received Image")
        self.label = QtWidgets.QLabel()
        self.label.setFixedSize(WIDTH * 2, HEIGHT * 2)
        self.label.setScaledContents(True)
        self.label.setStyleSheet("background: black")
        layout = QtWidgets.QVBoxLayout(self.widget)
        layout.addWidget(self.label)
        self.updated.connect(self._show, QtCore.Qt.QueuedConnection)
        self.widget.show()

    @QtCore.pyqtSlot(bytes)
    def _show(self, pixels):
        qimage = QtGui.QImage(pixels, WIDTH, HEIGHT, WIDTH, QtGui.QImage.Format_Grayscale8)
        self.label.setPixmap(QtGui.QPixmap.fromImage(qimage.copy()))


class analog_v2_image_sink(gr.sync_block):
    """Save synchronized frames and stream frequency-corrected phase for Qt."""

    def __init__(self, output_dir="receivedImage/v2", display=True,
                 frame_threshold=0.82, row_threshold=0.72,
                 search_window=120, rise_us=40.0, fall_us=65.0,
                 pixel_rate=100_000):
        gr.sync_block.__init__(self, name="Analog V2 Image Sink",
                               in_sig=[np.float32], out_sig=[np.float32])
        self._phase_rate = float(pixel_rate * 5)
        # Start with the measured offset; replace it after each decoded frame.
        self._frequency_offset_hz = 1.49
        self._correction_phase = 0.0
        self._previous_raw = None
        self._previous_unwrapped = None
        self._display_reference = None
        self._has_frame_estimate = False
        self._pending_rebase = False
        output = Path(output_dir)
        if not output.is_absolute():
            output = Path(__file__).resolve().parent / output
        self.writer = FrameWriter(output)
        # GRC introspects embedded blocks before it creates a QApplication.
        self._preview = (_ImagePreview() if display and
                         QtWidgets.QApplication.instance() is not None else None)
        self.decoder = AnalogV2Decoder(
            self._save_frame,
            frame_threshold=frame_threshold,
            row_threshold=row_threshold,
            search_window=search_window,
            rise_us=rise_us,
            fall_us=fall_us,
            pixel_rate=pixel_rate,
        )
        print(f"[analog v2] pixel_rate={pixel_rate} phase_rate={pixel_rate * 5} "
              f"output={output} preview={bool(self._preview)}", flush=True)

    def _save_frame(self, image, metadata):
        self._frequency_offset_hz = float(metadata["frequency_offset_hz"])
        if not self._has_frame_estimate:
            self._pending_rebase = True
            self._has_frame_estimate = True
        self.writer(image, metadata)
        if self._preview is not None:
            self._preview.updated.emit(image.tobytes())

    def work(self, input_items, output_items):
        raw = np.asarray(input_items[0], dtype=np.float64)
        self.decoder.feed(input_items[0])
        unwrapped = np.unwrap(raw)
        if self._previous_raw is not None:
            step = (raw[0] - self._previous_raw + np.pi) % (2 * np.pi) - np.pi
            unwrapped += self._previous_unwrapped + step - unwrapped[0]
        self._previous_raw = raw[-1]
        self._previous_unwrapped = unwrapped[-1]

        radians_per_sample = 2 * np.pi * self._frequency_offset_hz / self._phase_rate
        corrected = unwrapped - (self._correction_phase +
                                 radians_per_sample * np.arange(len(raw)))
        self._correction_phase += radians_per_sample * len(raw)
        if self._display_reference is None:
            self._display_reference = corrected[0]
        if self._pending_rebase:
            self._display_reference = corrected[0]
            self._pending_rebase = False
        # The startup phase can unwrap through many turns; modulo 2π keeps
        # the diagnostic centered without changing its frequency correction.
        relative = corrected - self._display_reference
        output_items[0][:] = ((relative + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)
        return len(raw)

    def stop(self):
        if self._preview is not None:
            self._preview.widget.close()
        return True
