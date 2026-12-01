#!/usr/bin/env python3
"""Capture the live analog backscatter path while emitting the CW exciter.

Run with the gnuradio310 Python interpreter.  The output is complex64 IQ at
500 ksample/s, after RX rotation and 10:1 decimation, unless --raw is given.
Metadata alongside the IQ records the actual UHD rates and gains.
"""

import argparse
import json
import time
from pathlib import Path

from gnuradio import analog, blocks, gr, uhd


def capture(args):
    fs = 5e6
    tb = gr.top_block("Analog square-wave capture")
    rx = uhd.usrp_source(
        f"addr={args.addr},recv_buff_size=24912805",
        uhd.stream_args(cpu_format="fc32", channels=[0]),
    )
    rx.set_subdev_spec("A:0", 0)
    rx.set_samp_rate(fs)
    rx.set_center_freq(args.rx_center_hz, 0)
    rx.set_antenna("RX2", 0)
    rx.set_bandwidth(fs, 0)
    rx.set_gain(args.rx_gain, 0)

    tx = uhd.usrp_sink(
        f"addr={args.addr}",
        uhd.stream_args(cpu_format="fc32", channels=[0]),
        "",
    )
    tx.set_subdev_spec("A:0", 0)
    tx.set_samp_rate(fs)
    tx.set_time_unknown_pps(uhd.time_spec(0))
    tx.set_center_freq(400e6, 0)
    tx.set_antenna("TX/RX", 0)
    tx.set_gain(args.tx_gain, 0)

    cw = analog.sig_source_c(0, analog.GR_CONST_WAVE, 0, 0, 1)
    tx_shift = blocks.rotator_cc(2 * 3.141592653589793 * 50e3 / fs, False)
    rx_shift = blocks.rotator_cc(-2 * 3.141592653589793 * args.rx_offset_hz / fs, False)
    decimate = blocks.keep_one_in_n(gr.sizeof_gr_complex, 10)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sink = blocks.file_sink(gr.sizeof_gr_complex, str(output), False)
    sink.set_unbuffered(False)
    tb.connect(cw, tx_shift, tx)
    if args.raw:
        tb.connect(rx, sink)
    else:
        tb.connect(rx, rx_shift, decimate, sink)

    started = time.time()
    try:
        tb.start()
        time.sleep(args.seconds)
    finally:
        tb.stop()
        tb.wait()
        sink.close()
    metadata = {
        "capture_start_unix": started,
        "duration_requested_s": args.seconds,
        "samples_complex64": output.stat().st_size // 8,
        "output_sample_rate_hz": rx.get_samp_rate() if args.raw else rx.get_samp_rate() / 10,
        "rx_center_hz": args.rx_center_hz,
        "tx_center_hz": 400e6,
        "rx_rotator_hz": 0 if args.raw else -args.rx_offset_hz,
        "tx_rotator_hz": 50e3,
        "rx_gain_db": rx.get_gain(0),
        "tx_gain_db": tx.get_gain(0),
        "antenna_rx": "RX2",
        "antenna_tx": "TX/RX",
        "device_addr": args.addr,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addr", default="192.168.10.2")
    parser.add_argument("--rx-gain", type=float, default=0.0)
    parser.add_argument("--rx-center-hz", type=float, default=400e6)
    parser.add_argument("--tx-gain", type=float, default=0.0)
    parser.add_argument("--rx-offset-hz", type=float, default=50e3)
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--raw", action="store_true", help="save full-rate RX IQ before rotation")
    parser.add_argument("--output", default="/tmp/analog_square_live.fc32")
    capture(parser.parse_args())
