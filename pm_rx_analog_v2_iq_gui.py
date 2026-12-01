#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: PM Analog V2 Receiver with IQ
# Author: zhangkun
# Description: Analog PM receiver with per-frame raw IQ capture, 20-row pilots, CW TX retained
# GNU Radio version: 3.10.4.0

from packaging.version import Version as StrictVersion

if __name__ == '__main__':
    import ctypes
    import sys
    if sys.platform.startswith('linux'):
        try:
            x11 = ctypes.cdll.LoadLibrary('libX11.so')
            x11.XInitThreads()
        except:
            print("Warning: failed to XInitThreads()")

from PyQt5 import Qt
from gnuradio import qtgui
from gnuradio.filter import firdes
import sip
from gnuradio import analog
from gnuradio import blocks
from gnuradio import filter
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from gnuradio import uhd
import time
import math
default = 'default'
import pm_rx_analog_v2_iq_gui_analog_v2_iq_image_sink_0 as analog_v2_iq_image_sink_0  # embedded python block



from gnuradio import qtgui

class pm_rx_analog_v2_iq_gui(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "PM Analog V2 Receiver with IQ", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("PM Analog V2 Receiver with IQ")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except:
            pass
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("GNU Radio", "pm_rx_analog_v2_iq_gui")

        try:
            if StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
                self.restoreGeometry(self.settings.value("geometry").toByteArray())
            else:
                self.restoreGeometry(self.settings.value("geometry"))
        except:
            pass

        ##################################################
        # Variables
        ##################################################
        self.samp_rate = samp_rate = 5e6
        self.rx_center_hz = rx_center_hz = 405e6
        self.pixel_rate = pixel_rate = 200e3
        self.if_freq = if_freq = 5e4*2

        ##################################################
        # Blocks
        ##################################################
        self.uhd_usrp_source_0 = uhd.usrp_source(
            ",".join(("addr=192.168.10.2", "recv_buff_size=24912805")),
            uhd.stream_args(
                cpu_format="fc32",
                args='',
                channels=list(range(0,1)),
            ),
        )
        self.uhd_usrp_source_0.set_subdev_spec('A:0', 0)
        self.uhd_usrp_source_0.set_samp_rate(samp_rate)
        # No synchronization enforced.

        self.uhd_usrp_source_0.set_center_freq(rx_center_hz, 0)
        self.uhd_usrp_source_0.set_antenna("RX2", 0)
        self.uhd_usrp_source_0.set_bandwidth(samp_rate, 0)
        self.uhd_usrp_source_0.set_gain(0, 0)
        self.uhd_usrp_sink_0 = uhd.usrp_sink(
            ",".join(("addr=192.168.10.2", "")),
            uhd.stream_args(
                cpu_format="fc32",
                args='',
                channels=list(range(0,1)),
            ),
            '',
        )
        self.uhd_usrp_sink_0.set_subdev_spec('A:0', 0)
        self.uhd_usrp_sink_0.set_samp_rate(samp_rate)
        self.uhd_usrp_sink_0.set_time_unknown_pps(uhd.time_spec(0))

        self.uhd_usrp_sink_0.set_center_freq(400e6, 0)
        self.uhd_usrp_sink_0.set_antenna('TX/RX', 0)
        self.uhd_usrp_sink_0.set_gain(0, 0)
        self.rational_resampler_xxx_0 = filter.rational_resampler_ccf(
                interpolation=(int(pixel_rate/50e3)),
                decimation=10,
                taps=[],
                fractional_bw=0.4)
        self.qtgui_time_sink_x_0_0 = qtgui.time_sink_f(
            (40960*2), #size
            pixel_rate/5, #samp_rate
            "Analog phase (diagnostic)", #name
            1, #number of inputs
            None # parent
        )
        self.qtgui_time_sink_x_0_0.set_update_time(0.10)
        self.qtgui_time_sink_x_0_0.set_y_axis(-3.14, 3.14)

        self.qtgui_time_sink_x_0_0.set_y_label('rad', "")

        self.qtgui_time_sink_x_0_0.enable_tags(True)
        self.qtgui_time_sink_x_0_0.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_x_0_0.enable_autoscale(False)
        self.qtgui_time_sink_x_0_0.enable_grid(True)
        self.qtgui_time_sink_x_0_0.enable_axis_labels(True)
        self.qtgui_time_sink_x_0_0.enable_control_panel(False)
        self.qtgui_time_sink_x_0_0.enable_stem_plot(False)


        labels = ['Corrected phase rad', 'Signal 2', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_time_sink_x_0_0.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_time_sink_x_0_0.set_line_label(i, labels[i])
            self.qtgui_time_sink_x_0_0.set_line_width(i, widths[i])
            self.qtgui_time_sink_x_0_0.set_line_color(i, colors[i])
            self.qtgui_time_sink_x_0_0.set_line_style(i, styles[i])
            self.qtgui_time_sink_x_0_0.set_line_marker(i, markers[i])
            self.qtgui_time_sink_x_0_0.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_x_0_0_win = sip.wrapinstance(self.qtgui_time_sink_x_0_0.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._qtgui_time_sink_x_0_0_win)
        self.low_pass_filter_0 = filter.fir_filter_ccf(
            2,
            firdes.low_pass(
                1,
                samp_rate,
                35e3,
                20e3,
                window.WIN_HAMMING,
                6.76))
        self.blocks_rotator_cc_rx_0_0 = blocks.rotator_cc((-2*math.pi*if_freq/samp_rate), False)
        self.blocks_rotator_cc_rx_0 = blocks.rotator_cc((2*math.pi*if_freq/samp_rate), False)
        self.blocks_null_sink_0 = blocks.null_sink(gr.sizeof_float*1)
        self.blocks_keep_one_in_n_gui = blocks.keep_one_in_n(gr.sizeof_float*1, 25)
        self.blocks_complex_to_magphase_0 = blocks.complex_to_magphase(1)
        self.analog_v2_iq_image_sink_0 = analog_v2_iq_image_sink_0.analog_v2_iq_image_sink(output_dir="receivedImage/V2_IQ", display=True, frame_threshold=0.82, row_threshold=0.72, search_window=120, rise_us=40.0, fall_us=65.0, pixel_rate=pixel_rate, iq_guard_ms=2.0, rx_center_hz=rx_center_hz)
        self.analog_const_source_x_0 = analog.sig_source_c(0, analog.GR_CONST_WAVE, 0, 0, 1)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.analog_const_source_x_0, 0), (self.blocks_rotator_cc_rx_0, 0))
        self.connect((self.analog_v2_iq_image_sink_0, 0), (self.blocks_keep_one_in_n_gui, 0))
        self.connect((self.blocks_complex_to_magphase_0, 1), (self.analog_v2_iq_image_sink_0, 1))
        self.connect((self.blocks_complex_to_magphase_0, 0), (self.blocks_null_sink_0, 0))
        self.connect((self.blocks_keep_one_in_n_gui, 0), (self.qtgui_time_sink_x_0_0, 0))
        self.connect((self.blocks_rotator_cc_rx_0, 0), (self.uhd_usrp_sink_0, 0))
        self.connect((self.blocks_rotator_cc_rx_0_0, 0), (self.low_pass_filter_0, 0))
        self.connect((self.low_pass_filter_0, 0), (self.rational_resampler_xxx_0, 0))
        self.connect((self.rational_resampler_xxx_0, 0), (self.blocks_complex_to_magphase_0, 0))
        self.connect((self.uhd_usrp_source_0, 0), (self.analog_v2_iq_image_sink_0, 0))
        self.connect((self.uhd_usrp_source_0, 0), (self.blocks_rotator_cc_rx_0_0, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("GNU Radio", "pm_rx_analog_v2_iq_gui")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.blocks_rotator_cc_rx_0.set_phase_inc((2*math.pi*self.if_freq/self.samp_rate))
        self.blocks_rotator_cc_rx_0_0.set_phase_inc((-2*math.pi*self.if_freq/self.samp_rate))
        self.low_pass_filter_0.set_taps(firdes.low_pass(1, self.samp_rate, 35e3, 20e3, window.WIN_HAMMING, 6.76))
        self.uhd_usrp_sink_0.set_samp_rate(self.samp_rate)
        self.uhd_usrp_source_0.set_samp_rate(self.samp_rate)
        self.uhd_usrp_source_0.set_bandwidth(self.samp_rate, 0)

    def get_rx_center_hz(self):
        return self.rx_center_hz

    def set_rx_center_hz(self, rx_center_hz):
        self.rx_center_hz = rx_center_hz
        self.analog_v2_iq_image_sink_0.rx_center_hz = self.rx_center_hz
        self.uhd_usrp_source_0.set_center_freq(self.rx_center_hz, 0)

    def get_pixel_rate(self):
        return self.pixel_rate

    def set_pixel_rate(self, pixel_rate):
        self.pixel_rate = pixel_rate
        self.analog_v2_iq_image_sink_0.pixel_rate = self.pixel_rate
        self.qtgui_time_sink_x_0_0.set_samp_rate(self.pixel_rate/5)

    def get_if_freq(self):
        return self.if_freq

    def set_if_freq(self, if_freq):
        self.if_freq = if_freq
        self.blocks_rotator_cc_rx_0.set_phase_inc((2*math.pi*self.if_freq/self.samp_rate))
        self.blocks_rotator_cc_rx_0_0.set_phase_inc((-2*math.pi*self.if_freq/self.samp_rate))




def main(top_block_cls=pm_rx_analog_v2_iq_gui, options=None):

    if StrictVersion("4.5.0") <= StrictVersion(Qt.qVersion()) < StrictVersion("5.0.0"):
        style = gr.prefs().get_string('qtgui', 'style', 'raster')
        Qt.QApplication.setGraphicsSystem(style)
    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    tb.start()

    tb.show()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    qapp.exec_()

if __name__ == '__main__':
    main()
