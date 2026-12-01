"""On-air byte timing for the 320x240 analog PM image receiver v2.

The external image modulator emits one byte at the selected pixel rate. Its existing
byte-to-phase mapping is used unchanged for image, pilot, and calibration
bytes.  This module describes timing only; the USRP TX remains a CW exciter.
"""

import numpy as np

WIDTH = 320
HEIGHT = 240
PIXEL_RATE = 100_000
PIXEL_RATES = (100_000, 200_000, 300_000, 400_000, 500_000)
ROWS_PER_GROUP = 20
CHIP_PIXELS = 16
CHIP_DURATION_S = CHIP_PIXELS / PIXEL_RATE
SAMPLES_PER_PIXEL = 5
FRAME_BYTES = 100_000

BARKER13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.int8)
BARKER7 = np.array([1, 1, 1, -1, -1, 1, -1], dtype=np.int8)
CAL_LEVELS = np.array([0, 32, 64, 96, 128, 160, 192, 224, 255], dtype=np.uint8)


def chip_pixels_for_rate(pixel_rate):
    """Keep every header, calibration, and row-marker chip at 160 us."""
    rate = int(pixel_rate)
    if rate != pixel_rate or rate not in PIXEL_RATES:
        raise ValueError(f"pixel_rate must be one of {PIXEL_RATES}")
    return rate * CHIP_PIXELS // PIXEL_RATE


def marker_bytes(code, chip_pixels=CHIP_PIXELS):
    return np.repeat(np.where(np.asarray(code) > 0, 255, 0).astype(np.uint8), chip_pixels)


HEADER = marker_bytes(BARKER13)
ROW_MARKER = marker_bytes(BARKER7)
CALIBRATION = np.repeat(CAL_LEVELS, CHIP_PIXELS)
GROUP_PIXELS = WIDTH * ROWS_PER_GROUP
GROUPS = HEIGHT // ROWS_PER_GROUP


def frame_content_byte_count(pixel_rate=PIXEL_RATE):
    """Bytes through the final Barker-7, excluding frame-end zero fill."""
    chip_pixels = chip_pixels_for_rate(pixel_rate)
    return WIDTH * HEIGHT + (len(BARKER13) + len(CAL_LEVELS)
                             + GROUPS * (1 + len(BARKER7))) * chip_pixels


def frame_byte_count(pixel_rate=PIXEL_RATE):
    """Total transmitted byte slots, including the frame-end zero fill."""
    chip_pixels_for_rate(pixel_rate)
    return FRAME_BYTES


def encode_frame(image, pixel_rate=PIXEL_RATE):
    """Reference encoder for one frame at the selected byte/pixel rate."""
    a = np.asarray(image, dtype=np.uint8)
    if a.shape != (HEIGHT, WIDTH):
        raise ValueError(f"image must have shape {(HEIGHT, WIDTH)}")
    chip_pixels = chip_pixels_for_rate(pixel_rate)
    header = marker_bytes(BARKER13, chip_pixels)
    calibration = np.repeat(CAL_LEVELS, chip_pixels)
    row_marker = marker_bytes(BARKER7, chip_pixels)
    parts = [header, calibration]
    for row in range(0, HEIGHT, ROWS_PER_GROUP):
        rows = a[row:row + ROWS_PER_GROUP].copy()
        rows[1::2] = rows[1::2, ::-1]
        guard = np.repeat(a[row, 0], chip_pixels)
        parts.extend((guard, rows.reshape(-1), row_marker))
    fill = FRAME_BYTES - frame_content_byte_count(pixel_rate)
    parts.append(np.zeros(fill, dtype=np.uint8))
    return np.concatenate(parts)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from PIL import Image

    parser = argparse.ArgumentParser(description="Build one v2 transmitter byte frame from a 320x240 image")
    parser.add_argument("image")
    parser.add_argument("output")
    parser.add_argument("--pixel-rate", type=int, choices=PIXEL_RATES, default=PIXEL_RATE,
                        help="bytes/pixels per second; default 100000")
    args = parser.parse_args()
    image = np.asarray(Image.open(args.image).convert("L"))
    frame = encode_frame(image, args.pixel_rate)
    Path(args.output).write_bytes(frame.tobytes())
    print(f"wrote {len(frame)} bytes at {args.pixel_rate} bytes/s to {args.output}")
