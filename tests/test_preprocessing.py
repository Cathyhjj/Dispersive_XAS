from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Dispersive_XAS.core.preprocessing import pre_process, pre_process_scan  # noqa: E402


def test_pre_process_handles_unsigned_detector_frames():
    data = np.full((8, 8), 103, dtype=np.uint16)
    flat = np.full((8, 8), 205, dtype=np.uint16)
    dark = np.full((8, 8), 5, dtype=np.uint16)
    data[:, :2] = 3  # dark exceeds the signal: must clip, not wrap around
    flat[:, -2:] = 0  # dead flatfield pixels: must not divide by zero

    result = pre_process(data, flat, dark=dark, denoise_size=1, savedata=False)

    assert np.isfinite(result["mux"]).all()
    np.testing.assert_allclose(result["mux"][:, 3], -np.log(98 / 200))
    assert result["data"][0, 0] == 1e-4
    assert result["flat"][0, -1] == 1e-4


def test_pre_process_scan_handles_integer_stacks():
    data = np.full((2, 6, 6), 50, dtype=np.int32)
    flat = np.full((2, 6, 6), 100, dtype=np.int32)
    flat[:, 0, :] = 0

    result = pre_process_scan(data, flat, denoise_size=1, savedata=False)

    assert np.isfinite(result["mux"]).all()
    np.testing.assert_allclose(result["mux"][:, 3, 3], np.log(2.0))


def test_pre_process_scan_denoises_each_frame_without_mixing_frames():
    # One frame with half the transmission (a transient, or another map point)
    # must survive denoising: a 3x3x3 median replaced it with its neighbours.
    data = np.full((7, 16, 16), 1000.0)
    flat = np.full((7, 16, 16), 2000.0)
    data[3] = 500.0

    result = pre_process_scan(data, flat, denoise_size=3, savedata=False)

    np.testing.assert_allclose(result["mux"][3], np.log(4.0))
    np.testing.assert_allclose(np.delete(result["mux"], 3, axis=0), np.log(2.0))
    single = pre_process(data[3], flat[3], denoise_size=3, savedata=False)
    np.testing.assert_allclose(result["mux"][3], single["mux"])
