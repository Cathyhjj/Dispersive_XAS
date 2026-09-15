"""Reproducible time-series analysis for dispersive Pt L3-edge XANES.

The image-to-spectrum extraction in this module intentionally follows the
``run_preview_20260420.ipynb`` workflow:

* average all flat-field frames within the saved tilted-band ROI;
* apply the configured spatial median filter to every sample frame;
* calculate ``mu = log(flatfield / sample)``;
* average inside one fixed tilted-band ROI; and
* edge-step-normalize a binned *raw-image* average.

The last point is important.  It matches the preview workflow's ``AVER_N``
path: frames are averaged before the logarithm and normalization, rather than
averaging already normalized spectra.  The implementation only reads the
one-row halo around the ROI needed by the 3x3 median filter; this is exactly
equivalent inside the ROI to filtering the full detector image, while making
large time-resolved files practical to process.

No HDF5 filename fallback is permitted here.  A scan UID is usable only when
``<raw_data_dir>/<uid>.h5`` exists and can be opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
from scipy import ndimage, signal

from .roi import (
    build_roi_mask,
    load_roi_json,
    normalize_roi_spec,
    prepare_roi_weights,
    roi_row_bounds,
)

__all__ = [
    "DEFAULT_CONFIG",
    "ScanRecord",
    "analyze_series",
    "build_series_manifest",
    "build_time_bins",
    "choose_flatfield",
    "main",
    "measure_pt_xanes",
    "parse_scan_table",
    "prepare_notebook_roi_weights",
    "recover_frame_timestamps",
    "resolve_config",
]


# This is deliberately the same permissive table grammar used in the preview
# notebook.  The non-greedy sample-name capture preserves spaces while keeping
# the UID, rather than the sample name, as the record identity.
_SCAN_LINE_RE = re.compile(
    r"^\s*(?P<idx>-?\d+)\s+"
    r"(?P<scan_id>\d+)\s+"
    r"(?P<time>\S+)\s+"
    r"(?P<sample_name>.+?)\s+"
    r"(?P<uid>[0-9a-fA-F-]{36})\s*$"
)

_FATAL_METRIC_FLAGS = {
    "missing_h5",
    "missing_flatfield",
    "low_snr",
    "normalization_failed",
    "white_line_fit_failed",
    "edge_fit_failed",
    "h5_read_failed",
}

_REQUIRED_QC_FLAGS = (
    "missing_h5",
    "missing_flatfield",
    "low_snr",
    "normalization_failed",
    "white_line_fit_failed",
    "edge_fit_failed",
    "multiple_derivative_peaks",
    "roi_signal_drift",
    "energy_calibration_missing",
)


DEFAULT_CONFIG: dict[str, Any] = {
    "series_id": "XANES_series",
    "sample_name_regex": "",
    "scan_table_path": "",
    "raw_data_dir": "",
    "roi_json_path": "",
    "output_dir": "",
    "flatfield_uid_override": None,
    "frame_bin_size": 5,
    "drop_incomplete_bins": True,
    "median_size": 3,
    # Explicitly request the binary weighted tilted ROI from the preview
    # notebook.  Newer package revisions use fractional boundary weights; the
    # default here avoids silently changing the packaged workflow.
    "roi_weighting": "notebook_binary",
    "normalization": {
        "mode": "edge_step",
        "pre_edge_window": [81, 110],
        "post_edge_window": [280, 300],
        "minimum_edge_step": 1.0e-8,
    },
    "metrics": {
        # Detector-pixel half-open windows.  Set window_unit='eV' only when a
        # validated energy calibration is configured.
        "window_unit": "pixel",
        "white_line_window": [190, 270],
        "edge_search_window": [120, 230],
        "savgol_window": 11,
        "savgol_polyorder": 2,
        "quadratic_half_window_points": 3,
        "multiple_derivative_peak_fraction": 0.80,
        "multiple_derivative_peak_min_distance": 4,
    },
    "quality_control": {
        "minimum_snr": 3.0,
        "roi_signal_drift_relative_threshold": 0.30,
    },
    "bootstrap": {
        "enabled": True,
        "replicates": 50,
        "minimum_frames": 5,
        "seed": 20260420,
    },
    "timestamp": {
        "epics_unix_offset": 631_152_000,
    },
    # A calibration is used only when the config states it is validated.  This
    # avoids treating arbitrary HDF5 attributes as a detector energy axis.
    "energy_calibration": {
        "mode": "none",
        "validated": False,
    },
}


@dataclass(frozen=True)
class ScanRecord:
    """One scan-table row.  ``uid`` is the sole unique identifier."""

    idx: int
    scan_id: int
    scan_time_text: str
    scan_time: datetime
    sample_name: str
    uid: str


def _deep_merge(default: Mapping[str, Any], supplied: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(default)
    for key, value in supplied.items():
        if isinstance(value, Mapping) and isinstance(default.get(key), Mapping):
            out[key] = _deep_merge(default[key], value)
        else:
            out[key] = value
    return out


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def resolve_config(config: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load a JSON config, apply defaults, and resolve its file paths.

    A mapping is accepted so tests and library callers do not need to create a
    temporary JSON file.  Relative paths in a JSON config are relative to that
    config file, not the current working directory.
    """

    if isinstance(config, Mapping):
        raw = dict(config)
        base_dir = Path.cwd()
        config_path = None
    else:
        config_path = Path(config).expanduser().resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("XANES analysis config must be a JSON object")
        base_dir = config_path.parent

    merged = _deep_merge(DEFAULT_CONFIG, raw)
    for field in ("scan_table_path", "raw_data_dir", "roi_json_path", "output_dir"):
        value = merged.get(field)
        if not value:
            raise ValueError(f"config field {field!r} is required")
        merged[field] = str(_resolve_path(str(value), base_dir))
    if config_path is not None:
        merged["source_config_path"] = str(config_path)
    return merged


def parse_scan_table(path: str | Path) -> list[ScanRecord]:
    """Parse every valid scan table row without de-duplicating sample names."""

    scan_path = Path(path)
    records: list[ScanRecord] = []
    for raw_line in scan_path.read_text(encoding="utf-8").splitlines():
        match = _SCAN_LINE_RE.match(raw_line)
        if match is None:
            continue
        fields = match.groupdict()
        records.append(
            ScanRecord(
                idx=int(fields["idx"]),
                scan_id=int(fields["scan_id"]),
                scan_time_text=fields["time"],
                scan_time=datetime.strptime(fields["time"], "%Y-%m-%d:%H-%M"),
                sample_name=fields["sample_name"],
                uid=fields["uid"].lower(),
            )
        )
    return records


def _is_flatfield(record: ScanRecord) -> bool:
    return "flatfield" in record.sample_name.lower()


def choose_flatfield(
    sample: ScanRecord,
    records: Sequence[ScanRecord],
    flatfield_uid_override: str | None = None,
) -> ScanRecord | None:
    """Select a flatfield by configured UID or nearest scan-table time."""

    flatfields = [record for record in records if _is_flatfield(record)]
    if flatfield_uid_override:
        target = str(flatfield_uid_override).strip().lower()
        selected = next((record for record in records if record.uid == target), None)
        if selected is None:
            raise ValueError(f"flatfield_uid_override={target!r} was not found in the scan table")
        if not _is_flatfield(selected):
            raise ValueError(
                f"flatfield_uid_override={target!r} is {selected.sample_name!r}, not a flatfield"
            )
        return selected
    if not flatfields:
        return None
    return min(
        flatfields,
        key=lambda record: abs((sample.scan_time - record.scan_time).total_seconds()),
    )


def _exact_uid_h5_path(raw_data_dir: str | Path, uid: str) -> Path:
    """Return only the strict required ``<uid>.h5`` path; never a fallback."""

    return Path(raw_data_dir) / f"{str(uid).lower()}.h5"


def _manifest_flags(sample_path: Path, flat_path: Path | None) -> list[str]:
    flags: list[str] = []
    if not sample_path.is_file():
        flags.append("missing_h5")
    if flat_path is None or not flat_path.is_file():
        flags.append("missing_flatfield")
    return flags


def _join_flags(flags: Iterable[str]) -> str:
    seen: set[str] = set()
    ordered: list[str] = []
    for flag in flags:
        if flag and flag not in seen:
            seen.add(flag)
            ordered.append(str(flag))
    return ";".join(ordered)


def _split_flags(value: Any) -> list[str]:
    if value is None:
        return []
    return [part for part in str(value).split(";") if part]


def build_series_manifest(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build one manifest row per UID-matched sample scan.

    Selection is regex-based and preserves source records even when two scans
    have the same sample name.  Manifest paths are exact UID HDF5 names.
    """

    records = parse_scan_table(config["scan_table_path"])
    pattern_text = str(config.get("sample_name_regex") or "")
    if not pattern_text:
        raise ValueError("sample_name_regex must be non-empty; use config rather than hard-coding a series")
    pattern = re.compile(pattern_text)
    selected = [record for record in records if not _is_flatfield(record) and pattern.search(record.sample_name)]
    selected.sort(key=lambda record: (record.scan_time, record.scan_id, record.uid))

    rows: list[dict[str, Any]] = []
    for series_index, sample in enumerate(selected):
        flat = choose_flatfield(sample, records, config.get("flatfield_uid_override"))
        sample_path = _exact_uid_h5_path(config["raw_data_dir"], sample.uid)
        flat_path = _exact_uid_h5_path(config["raw_data_dir"], flat.uid) if flat else None
        flags = _manifest_flags(sample_path, flat_path)
        rows.append(
            {
                "series_id": config["series_id"],
                "series_scan_index": series_index,
                "sample_name": sample.sample_name,
                "sample_uid": sample.uid,
                "scan_id": sample.scan_id,
                "scan_table_timestamp": sample.scan_time_text,
                "flatfield_name": flat.sample_name if flat else "",
                "flatfield_uid": flat.uid if flat else "",
                "hdf5_path": str(sample_path),
                "flatfield_hdf5_path": str(flat_path) if flat_path else "",
                "hdf5_exact_name": sample_path.name,
                "flatfield_hdf5_exact_name": flat_path.name if flat_path else "",
                "manifest_qc_flags": _join_flags(flags),
            }
        )
    return rows


def build_time_bins(
    n_frames: int,
    bin_size: int,
    *,
    drop_incomplete: bool = True,
) -> list[tuple[int, int]]:
    """Return half-open frame bins, matching preview ``AVER_N`` semantics."""

    n_frames = int(n_frames)
    bin_size = int(bin_size)
    if n_frames < 0 or bin_size <= 0:
        raise ValueError("n_frames must be >= 0 and bin_size must be > 0")
    bins: list[tuple[int, int]] = []
    for start in range(0, n_frames, bin_size):
        stop = min(start + bin_size, n_frames)
        if drop_incomplete and stop - start < bin_size:
            break
        bins.append((start, stop))
    return bins


def _finite_monotonic_frame_times(values: np.ndarray, n_frames: int) -> np.ndarray | None:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size < n_frames:
        return None
    arr = arr[:n_frames]
    if not np.all(np.isfinite(arr)):
        return None
    differences = np.diff(arr)
    # A genuine per-frame clock must advance for most frames.  A scalar value
    # repeated for a whole scan is not a reliable time-resolved axis.
    if differences.size and (np.count_nonzero(differences > 0) < max(1, differences.size // 2)):
        return None
    if np.any(differences < 0):
        return None
    return arr


def recover_frame_timestamps(
    h5: h5py.File,
    n_frames: int,
    *,
    epics_unix_offset: float = 631_152_000,
) -> tuple[np.ndarray | None, str]:
    """Read reliable per-frame timestamps in Unix seconds when available.

    The packaged Lambda files use EPICS epoch seconds in NDArrayTimeStamp and
    the (seconds, nanoseconds) pair.  The well-named frame datasets are used
    before any unlabelled ``performance/timestamp`` array.
    """

    base = "/entry/instrument/NDAttributes"
    ts_path = f"{base}/NDArrayTimeStamp"
    if ts_path in h5:
        values = _finite_monotonic_frame_times(np.asarray(h5[ts_path]), n_frames)
        if values is not None:
            # Values near 1.1e9 are EPICS seconds (epoch 1990), whereas Unix
            # times for this workflow are near 1.7e9.  The check prevents an
            # explicit Unix timestamp from being offset twice.
            if float(np.nanmedian(values)) < 1_500_000_000:
                values = values + float(epics_unix_offset)
            return values, "NDArrayTimeStamp"

    sec_path = f"{base}/NDArrayEpicsTSSec"
    nsec_path = f"{base}/NDArrayEpicsTSnSec"
    if sec_path in h5:
        seconds = _finite_monotonic_frame_times(np.asarray(h5[sec_path]), n_frames)
        if seconds is not None:
            if nsec_path in h5:
                nsec = np.asarray(h5[nsec_path], dtype=np.float64).reshape(-1)
                if nsec.size >= n_frames and np.all(np.isfinite(nsec[:n_frames])):
                    seconds = seconds + nsec[:n_frames] * 1.0e-9
            return seconds + float(epics_unix_offset), "NDArrayEpicsTSSec+NSec"
    return None, "sequential_index"


def _validate_pixel_window(window: Sequence[int | float], width: int, name: str) -> tuple[int, int]:
    if len(window) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    start, stop = sorted((int(window[0]), int(window[1])))
    if not (0 <= start < stop <= int(width)):
        raise ValueError(
            f"{name}={tuple(window)!r} is outside detector width {width}; expected 0 <= start < stop <= {width}"
        )
    return start, stop


def _window_indices(
    window: Sequence[int | float],
    *,
    width: int,
    axis: np.ndarray,
    unit: str,
    name: str,
) -> tuple[int, int]:
    if unit.lower() == "pixel":
        return _validate_pixel_window(window, width, name)
    if unit.lower() != "ev":
        raise ValueError("metrics.window_unit must be 'pixel' or 'eV'")
    lo, hi = sorted((float(window[0]), float(window[1])))
    keep = np.flatnonzero((axis >= lo) & (axis <= hi))
    if keep.size < 3:
        raise ValueError(f"{name}={tuple(window)!r} eV contains fewer than three calibrated points")
    return int(keep.min()), int(keep.max()) + 1


def _safe_savgol(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return arr.copy()
    width = int(window)
    if width <= 2:
        return arr.copy()
    width = min(width, arr.size if arr.size % 2 else arr.size - 1)
    if width <= int(polyorder) or width < 3:
        return arr.copy()
    if width % 2 == 0:
        width -= 1
    return np.asarray(signal.savgol_filter(arr, width, int(polyorder), mode="interp"), dtype=np.float64)


def _quadratic_peak(
    axis: np.ndarray,
    values: np.ndarray,
    start: int,
    stop: int,
    half_window: int,
) -> tuple[float, float, bool]:
    """Fit a concave local quadratic around a discrete maximum.

    Returns ``(position, height, success)``.  The vertex must lie inside both
    the local fit support and the fixed search window, preventing an unstable
    extrapolated fit from being reported as a white-line or edge coordinate.
    """

    segment = np.asarray(values[start:stop], dtype=np.float64)
    finite = np.isfinite(segment)
    if segment.size < 3 or not np.any(finite):
        return math.nan, math.nan, False
    local_peak = int(np.nanargmax(np.where(finite, segment, -np.inf)))
    peak = start + local_peak
    fit_start = max(start, peak - int(half_window))
    fit_stop = min(stop, peak + int(half_window) + 1)
    x = np.asarray(axis[fit_start:fit_stop], dtype=np.float64)
    y = np.asarray(values[fit_start:fit_stop], dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(keep) < 3:
        return math.nan, math.nan, False
    try:
        a, b, c = np.polyfit(x[keep], y[keep], deg=2)
    except (np.linalg.LinAlgError, ValueError):
        return math.nan, math.nan, False
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)) or a >= 0:
        return math.nan, math.nan, False
    vertex = -b / (2.0 * a)
    fit_lo, fit_hi = float(np.min(x[keep])), float(np.max(x[keep]))
    window_values = np.asarray(axis[start:stop], dtype=np.float64)
    window_lo, window_hi = float(np.nanmin(window_values)), float(np.nanmax(window_values))
    if not (fit_lo <= vertex <= fit_hi and window_lo <= vertex <= window_hi):
        return math.nan, math.nan, False
    height = a * vertex * vertex + b * vertex + c
    if not np.isfinite(height):
        return math.nan, math.nan, False
    return float(vertex), float(height), True


def _snr(spectrum: np.ndarray, pre_window: tuple[int, int], post_window: tuple[int, int]) -> float:
    pre = np.asarray(spectrum[pre_window[0] : pre_window[1]], dtype=np.float64)
    post = np.asarray(spectrum[post_window[0] : post_window[1]], dtype=np.float64)
    if not (np.all(np.isfinite(pre)) and np.all(np.isfinite(post))):
        return math.nan
    noise = float(np.std(pre, ddof=1)) if pre.size > 1 else math.nan
    step = abs(float(np.mean(post) - np.mean(pre)))
    if not np.isfinite(noise):
        return math.nan
    if noise <= np.finfo(float).eps:
        return math.inf if step > 0 else math.nan
    return step / noise


def measure_pt_xanes(
    spectrum: np.ndarray,
    axis: np.ndarray,
    *,
    pre_edge_window: tuple[int, int],
    post_edge_window: tuple[int, int],
    white_line_window: tuple[int, int],
    edge_search_window: tuple[int, int],
    savgol_window: int,
    savgol_polyorder: int,
    quadratic_half_window_points: int,
    minimum_snr: float,
    multiple_derivative_peak_fraction: float,
    multiple_derivative_peak_min_distance: int,
) -> dict[str, Any]:
    """Measure fixed-window white-line height and derivative-maximum E0.

    ``edge_position`` is the maximum of the first derivative, followed by a
    local quadratic refinement of that derivative peak.  It is not a root of
    the derivative, which would be a different physical definition.
    """

    values = np.asarray(spectrum, dtype=np.float64)
    x = np.asarray(axis, dtype=np.float64)
    flags: list[str] = []
    out: dict[str, Any] = {
        "white_line_intensity": math.nan,
        "white_line_position": math.nan,
        "edge_position": math.nan,
        "edge_derivative_peak": math.nan,
        "snr": math.nan,
        "smoothed_spectrum": np.full(values.shape, np.nan, dtype=np.float64),
        "flags": flags,
    }
    if values.ndim != 1 or x.ndim != 1 or values.size != x.size or values.size < 5:
        flags.extend(("normalization_failed", "white_line_fit_failed", "edge_fit_failed"))
        return out
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(x))):
        flags.extend(("normalization_failed", "white_line_fit_failed", "edge_fit_failed"))
        return out

    out["snr"] = _snr(values, pre_edge_window, post_edge_window)
    if not np.isfinite(out["snr"]) or out["snr"] < float(minimum_snr):
        flags.append("low_snr")
        # Retain the spectrum in the NPZ, but do not turn a low-SNR numerical
        # extremum into a scientific point estimate.
        return out

    smooth = _safe_savgol(values, savgol_window, savgol_polyorder)
    out["smoothed_spectrum"] = smooth
    wl_position, wl_height, wl_ok = _quadratic_peak(
        x,
        smooth,
        white_line_window[0],
        white_line_window[1],
        quadratic_half_window_points,
    )
    if wl_ok:
        out["white_line_position"] = wl_position
        out["white_line_intensity"] = wl_height
    else:
        flags.append("white_line_fit_failed")

    derivative = np.gradient(smooth, x)
    search = np.asarray(derivative[edge_search_window[0] : edge_search_window[1]], dtype=np.float64)
    if search.size < 3 or not np.any(np.isfinite(search)):
        flags.append("edge_fit_failed")
        return out

    finite_search = np.where(np.isfinite(search), search, -np.inf)
    max_derivative = float(np.max(finite_search))
    if not np.isfinite(max_derivative) or max_derivative <= 0:
        flags.append("edge_fit_failed")
        return out
    local_peaks, _ = signal.find_peaks(search, distance=max(1, int(multiple_derivative_peak_min_distance)))
    if local_peaks.size:
        competing = local_peaks[search[local_peaks] >= max_derivative * float(multiple_derivative_peak_fraction)]
        if competing.size > 1:
            flags.append("multiple_derivative_peaks")

    edge_position, edge_height, edge_ok = _quadratic_peak(
        x,
        derivative,
        edge_search_window[0],
        edge_search_window[1],
        quadratic_half_window_points,
    )
    if edge_ok:
        out["edge_position"] = edge_position
        out["edge_derivative_peak"] = edge_height
    else:
        flags.append("edge_fit_failed")
    return out


def prepare_notebook_roi_weights(
    shape: tuple[int, int],
    roi: Mapping[str, Any],
    *,
    weighting: str = "notebook_binary",
    dtype: np.dtype | type = np.float32,
) -> tuple[dict[str, Any], tuple[int, int], np.ndarray, np.ndarray]:
    """Prepare ROI weights with an explicit preview-notebook compatibility mode."""

    mode = str(weighting).lower()
    if mode == "current_fractional":
        return prepare_roi_weights(shape, roi=roi, dtype=dtype)
    if mode != "notebook_binary":
        raise ValueError("roi_weighting must be 'notebook_binary' or 'current_fractional'")
    roi_spec = normalize_roi_spec(shape, roi=roi)
    r0, r1 = roi_row_bounds(shape, roi=roi_spec)
    weights = build_roi_mask(shape, roi=roi_spec)[r0:r1, :].astype(dtype, copy=False)
    denominator = np.clip(weights.sum(axis=0, keepdims=True), 1.0, None).astype(dtype, copy=False)
    return roi_spec, (r0, r1), weights, denominator


def _filter_roi_frames(
    context_frames: np.ndarray,
    *,
    context_row_start: int,
    roi_rows: tuple[int, int],
    median_size: int,
) -> np.ndarray:
    """Return median-filtered ROI rows from a one-row contextual crop.

    The caller reads ``r0-1:r1+1`` (clipped at detector boundaries).  Because
    the filter has radius one for the workflow's 3x3 kernel, the returned rows
    are identical to filtering the full frame then slicing the ROI.
    """

    frames = np.asarray(context_frames, dtype=np.float32)
    if frames.ndim != 3:
        raise ValueError("context_frames must have shape (frames, rows, columns)")
    r0, r1 = roi_rows
    if int(median_size) > 1:
        kernel = int(median_size)
        if kernel % 2 == 0:
            kernel += 1
        frames = ndimage.median_filter(frames, size=(1, kernel, kernel), mode="nearest")
    start = r0 - int(context_row_start)
    stop = r1 - int(context_row_start)
    if start < 0 or stop > frames.shape[1]:
        raise ValueError("context crop does not contain the requested ROI rows")
    return np.asarray(frames[:, start:stop, :], dtype=np.float32)


def _normalize_raw_spectra(
    raw_spectra: np.ndarray,
    pre_window: tuple[int, int],
    post_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(raw_spectra, dtype=np.float64)
    pre = np.mean(values[..., pre_window[0] : pre_window[1]], axis=-1, keepdims=True)
    post = np.mean(values[..., post_window[0] : post_window[1]], axis=-1, keepdims=True)
    step = post - pre
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = (values - pre) / (step + 1.0e-12)
    normalized[~np.isfinite(normalized)] = 0.0
    return normalized, np.squeeze(step, axis=-1)


def _spectra_from_filtered_roi(
    filtered_roi_frames: np.ndarray,
    flat_average: np.ndarray,
    row_weights: np.ndarray,
    column_weight_sum: np.ndarray,
    pre_window: tuple[int, int],
    post_window: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Make a normalized spectrum for one or many bootstrap image averages."""

    frames = np.asarray(filtered_roi_frames, dtype=np.float32)
    if frames.ndim == 3:
        averaged = frames.mean(axis=0)
    elif frames.ndim == 4:
        averaged = frames.mean(axis=1)
    else:
        raise ValueError("filtered_roi_frames must be 3-D or 4-D")
    with np.errstate(divide="ignore", invalid="ignore"):
        mux = np.log(np.asarray(flat_average, dtype=np.float32) / averaged)
    mux[~np.isfinite(mux)] = 0.0
    if mux.ndim == 2:
        raw = (mux * row_weights).sum(axis=0) / column_weight_sum[0]
    else:
        raw = (mux * row_weights[None, :, :]).sum(axis=1) / column_weight_sum
    return _normalize_raw_spectra(raw, pre_window, post_window)


def _stable_rng(seed: int, uid: str, frame_start: int) -> np.random.Generator:
    material = f"{int(seed)}|{uid}|{int(frame_start)}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")
    return np.random.default_rng(value)


def _bootstrap_uncertainties(
    filtered_roi_frames: np.ndarray,
    flat_average: np.ndarray,
    row_weights: np.ndarray,
    column_weight_sum: np.ndarray,
    *,
    pre_window: tuple[int, int],
    post_window: tuple[int, int],
    axis: np.ndarray,
    metric_kwargs: Mapping[str, Any],
    replicates: int,
    seed: int,
    uid: str,
    frame_start: int,
) -> tuple[float, float, int]:
    """Bootstrap a bin by resampling its frames using the same estimator.

    Spatially filtered raw frames are resampled, then averaged, corrected by
    the flatfield, ROI-averaged, and normalized.  This retains the preview
    workflow's order of operations rather than bootstrapping post-hoc metric
    residuals.
    """

    frame_count = int(filtered_roi_frames.shape[0])
    replicates = int(replicates)
    if frame_count < 2 or replicates < 2:
        return math.nan, math.nan, 0
    rng = _stable_rng(seed, uid, frame_start)
    indices = rng.integers(0, frame_count, size=(replicates, frame_count))
    # Vectorized image means make bootstrap practical even for a long scan.
    resampled = filtered_roi_frames[indices]
    spectra, _steps = _spectra_from_filtered_roi(
        resampled,
        flat_average,
        row_weights,
        column_weight_sum,
        pre_window,
        post_window,
    )
    wl_values: list[float] = []
    edge_values: list[float] = []
    for row in spectra:
        metric = measure_pt_xanes(row, axis, **metric_kwargs)
        if np.isfinite(metric["white_line_intensity"]):
            wl_values.append(float(metric["white_line_intensity"]))
        if np.isfinite(metric["edge_position"]):
            edge_values.append(float(metric["edge_position"]))
    wl_std = float(np.std(wl_values, ddof=1)) if len(wl_values) >= 2 else math.nan
    edge_std = float(np.std(edge_values, ddof=1)) if len(edge_values) >= 2 else math.nan
    return wl_std, edge_std, min(len(wl_values), len(edge_values))


def _energy_axis(
    calibration: Mapping[str, Any],
    h5: h5py.File,
    width: int,
) -> tuple[np.ndarray, bool, str]:
    """Return a validated physical axis or detector pixels.

    It is intentional that ``mode='none'`` is not inferred from a peak,
    white-line alignment, or a plausible Pt edge.  Such alignment would erase
    the very edge shifts this analysis is intended to measure.
    """

    fallback = np.arange(width, dtype=np.float64)
    mode = str(calibration.get("mode", "none")).lower()
    if mode == "none" or not bool(calibration.get("validated", False)):
        return fallback, False, "no_validated_energy_calibration"
    try:
        if mode == "linear":
            slope = float(calibration["slope_eV_per_pixel"])
            intercept = float(calibration["intercept_eV"])
            axis = intercept + slope * fallback
        elif mode == "hdf5_dataset":
            path = str(calibration["dataset_path"])
            if path not in h5:
                raise KeyError(path)
            axis = np.asarray(h5[path], dtype=np.float64).reshape(-1)
        elif mode == "values":
            axis = np.asarray(calibration["values_eV"], dtype=np.float64).reshape(-1)
        else:
            raise ValueError(f"unsupported energy_calibration.mode={mode!r}")
        if axis.size != width or not np.all(np.isfinite(axis)):
            raise ValueError("energy calibration must provide one finite value per detector column")
        changes = np.diff(axis)
        if not (np.all(changes > 0) or np.all(changes < 0)):
            raise ValueError("energy calibration axis must be strictly monotonic")
        return axis, True, f"validated_{mode}"
    except (KeyError, TypeError, ValueError):
        return fallback, False, "invalid_energy_calibration"


def _iso_timestamp(value: float) -> str:
    if not np.isfinite(value):
        return ""
    return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _empty_result(manifest: Mapping[str, Any], flags: Sequence[str], *, sequential_index: int) -> dict[str, Any]:
    return {
        "series_id": manifest["series_id"],
        "sample_name": manifest["sample_name"],
        "sample_uid": manifest["sample_uid"],
        "flatfield_uid": manifest.get("flatfield_uid", ""),
        "hdf5_path": manifest["hdf5_path"],
        "flatfield_hdf5_path": manifest.get("flatfield_hdf5_path", ""),
        "scan_table_timestamp": manifest.get("scan_table_timestamp", ""),
        "frame_start": math.nan,
        "frame_stop": math.nan,
        "frame_count": 0,
        "frame_timestamp_utc": "",
        "time_axis_source": "sequential_index",
        "sequential_index": sequential_index,
        "elapsed_time_s": math.nan,
        "roi_signal": math.nan,
        "snr": math.nan,
        "white_line_intensity": math.nan,
        "white_line_uncertainty": math.nan,
        "white_line_position": math.nan,
        "edge_position": math.nan,
        "edge_position_uncertainty": math.nan,
        "delta_edge_position": math.nan,
        "bootstrap_valid_replicates": 0,
        "qc_flags": _join_flags(flags),
        "analysis_status": "failed",
    }


def _process_manifest_row(
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    roi: Mapping[str, Any],
    *,
    sequential_start: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray], bool, str]:
    """Process one strict-UID HDF5 file into binned results and spectra."""

    manifest_flags = _split_flags(manifest.get("manifest_qc_flags", ""))
    if manifest_flags:
        return [
            _empty_result(manifest, manifest_flags, sequential_index=sequential_start)
        ], [], [], False, "no_validated_energy_calibration"

    try:
        sample_path = Path(manifest["hdf5_path"])
        flat_path = Path(manifest["flatfield_hdf5_path"])
        with h5py.File(sample_path, "r") as sample_h5, h5py.File(flat_path, "r") as flat_h5:
            data = sample_h5["/entry/data/data"]
            flat = flat_h5["/entry/data/data"]
            if data.ndim != 3 or flat.ndim != 3:
                raise ValueError("/entry/data/data must be a 3-D (frames, rows, columns) dataset")
            if data.shape[1:] != flat.shape[1:]:
                raise ValueError("sample and flatfield detector shapes differ")
            shape = (int(data.shape[1]), int(data.shape[2]))
            _roi_spec, roi_rows, row_weights, column_weight_sum = prepare_notebook_roi_weights(
                shape,
                roi,
                weighting=config["roi_weighting"],
                dtype=np.float32,
            )
            r0, r1 = roi_rows
            # This exactly matches preview's flatfield operation: all flat
            # frames are averaged first, restricted to the ROI bounding rows.
            flat_average = np.asarray(flat[:, r0:r1, :], dtype=np.float32).mean(axis=0)

            norm = config["normalization"]
            pre_window = _validate_pixel_window(norm["pre_edge_window"], shape[1], "pre_edge_window")
            post_window = _validate_pixel_window(norm["post_edge_window"], shape[1], "post_edge_window")
            axis, calibrated, calibration_source = _energy_axis(config["energy_calibration"], sample_h5, shape[1])
            metric_config = config["metrics"]
            window_unit = str(metric_config.get("window_unit", "pixel"))
            if window_unit.lower() == "ev" and not calibrated:
                raise ValueError("eV metric windows require a validated energy calibration")
            white_window = _window_indices(
                metric_config["white_line_window"],
                width=shape[1],
                axis=axis,
                unit=window_unit,
                name="white_line_window",
            )
            edge_window = _window_indices(
                metric_config["edge_search_window"],
                width=shape[1],
                axis=axis,
                unit=window_unit,
                name="edge_search_window",
            )
            metric_kwargs = {
                "pre_edge_window": pre_window,
                "post_edge_window": post_window,
                "white_line_window": white_window,
                "edge_search_window": edge_window,
                "savgol_window": int(metric_config["savgol_window"]),
                "savgol_polyorder": int(metric_config["savgol_polyorder"]),
                "quadratic_half_window_points": int(metric_config["quadratic_half_window_points"]),
                "minimum_snr": float(config["quality_control"]["minimum_snr"]),
                "multiple_derivative_peak_fraction": float(metric_config["multiple_derivative_peak_fraction"]),
                "multiple_derivative_peak_min_distance": int(metric_config["multiple_derivative_peak_min_distance"]),
            }
            frame_times, time_source = recover_frame_timestamps(
                sample_h5,
                int(data.shape[0]),
                epics_unix_offset=float(config["timestamp"]["epics_unix_offset"]),
            )
            bins = build_time_bins(
                int(data.shape[0]),
                int(config["frame_bin_size"]),
                drop_incomplete=bool(config["drop_incomplete_bins"]),
            )
            results: list[dict[str, Any]] = []
            raw_spectra: list[np.ndarray] = []
            smoothed_spectra: list[np.ndarray] = []
            bootstrap = config["bootstrap"]
            context_pad = max(0, int(config["median_size"]) // 2)

            for local_index, (frame_start, frame_stop) in enumerate(bins):
                context_start = max(0, r0 - context_pad)
                context_stop = min(shape[0], r1 + context_pad)
                context = np.asarray(
                    data[frame_start:frame_stop, context_start:context_stop, :],
                    dtype=np.float32,
                )
                filtered_roi = _filter_roi_frames(
                    context,
                    context_row_start=context_start,
                    roi_rows=roi_rows,
                    median_size=int(config["median_size"]),
                )
                normalized, edge_step = _spectra_from_filtered_roi(
                    filtered_roi,
                    flat_average,
                    row_weights,
                    column_weight_sum,
                    pre_window,
                    post_window,
                )
                spectrum = np.asarray(normalized, dtype=np.float64)
                flags: list[str] = []
                if not np.isfinite(edge_step) or abs(float(edge_step)) < float(norm["minimum_edge_step"]):
                    flags.append("normalization_failed")
                if not calibrated:
                    flags.append("energy_calibration_missing")
                metric = measure_pt_xanes(spectrum, axis, **metric_kwargs)
                flags.extend(metric["flags"])
                if "normalization_failed" in flags:
                    metric["white_line_intensity"] = math.nan
                    metric["edge_position"] = math.nan
                bootstrap_wl = math.nan
                bootstrap_edge = math.nan
                bootstrap_count = 0
                if (
                    bool(bootstrap.get("enabled", False))
                    and filtered_roi.shape[0] >= int(bootstrap.get("minimum_frames", 2))
                    and "normalization_failed" not in flags
                    and "low_snr" not in flags
                ):
                    bootstrap_wl, bootstrap_edge, bootstrap_count = _bootstrap_uncertainties(
                        filtered_roi,
                        flat_average,
                        row_weights,
                        column_weight_sum,
                        pre_window=pre_window,
                        post_window=post_window,
                        axis=axis,
                        metric_kwargs=metric_kwargs,
                        replicates=int(bootstrap.get("replicates", 0)),
                        seed=int(bootstrap.get("seed", 0)),
                        uid=str(manifest["sample_uid"]),
                        frame_start=frame_start,
                    )
                timestamp = (
                    float(np.mean(frame_times[frame_start:frame_stop]))
                    if frame_times is not None
                    else math.nan
                )
                status = "failed" if set(flags) & _FATAL_METRIC_FLAGS else ("warning" if flags else "ok")
                results.append(
                    {
                        "series_id": manifest["series_id"],
                        "sample_name": manifest["sample_name"],
                        "sample_uid": manifest["sample_uid"],
                        "flatfield_uid": manifest.get("flatfield_uid", ""),
                        "hdf5_path": manifest["hdf5_path"],
                        "flatfield_hdf5_path": manifest.get("flatfield_hdf5_path", ""),
                        "scan_table_timestamp": manifest.get("scan_table_timestamp", ""),
                        "frame_start": frame_start,
                        "frame_stop": frame_stop,
                        "frame_count": frame_stop - frame_start,
                        "frame_timestamp_utc": _iso_timestamp(timestamp),
                        "time_axis_source": time_source,
                        "sequential_index": sequential_start + local_index,
                        "elapsed_time_s": timestamp,
                        "roi_signal": float(np.mean(filtered_roi)),
                        "snr": metric["snr"],
                        "white_line_intensity": metric["white_line_intensity"],
                        "white_line_uncertainty": bootstrap_wl,
                        "white_line_position": metric["white_line_position"],
                        "edge_position": metric["edge_position"],
                        "edge_position_uncertainty": bootstrap_edge,
                        "delta_edge_position": math.nan,
                        "bootstrap_valid_replicates": bootstrap_count,
                        "qc_flags": _join_flags(flags),
                        "analysis_status": status,
                    }
                )
                raw_spectra.append(spectrum)
                smoothed_spectra.append(np.asarray(metric["smoothed_spectrum"], dtype=np.float64))
            return results, raw_spectra, smoothed_spectra, calibrated, calibration_source
    except Exception:
        flags = list(manifest_flags)
        if "missing_flatfield" not in flags and "missing_h5" not in flags:
            flags.append("h5_read_failed")
        result = _empty_result(manifest, flags, sequential_index=sequential_start)
        result["processing_error"] = traceback.format_exc(limit=1).strip().replace("\n", " | ")
        return [result], [], [], False, "no_validated_energy_calibration"


def _apply_time_and_qc_postprocessing(results: list[dict[str, Any]], config: Mapping[str, Any]) -> None:
    """Calculate elapsed time, fixed-reference deltas, and ROI drift flags."""

    real_times = [float(row["elapsed_time_s"]) for row in results if np.isfinite(row["elapsed_time_s"])]
    if real_times:
        start = min(real_times)
        for row in results:
            value = float(row["elapsed_time_s"])
            if np.isfinite(value):
                row["elapsed_time_s"] = value - start

    finite_edges = [float(row["edge_position"]) for row in results if np.isfinite(row["edge_position"])]
    reference_edge = finite_edges[0] if finite_edges else math.nan
    for row in results:
        edge = float(row["edge_position"])
        row["delta_edge_position"] = edge - reference_edge if np.isfinite(edge) and np.isfinite(reference_edge) else math.nan

    signals = [float(row["roi_signal"]) for row in results if np.isfinite(row["roi_signal"])]
    if signals:
        reference_signal = signals[0]
        threshold = float(config["quality_control"]["roi_signal_drift_relative_threshold"])
        if abs(reference_signal) > np.finfo(float).eps:
            for row in results:
                value = float(row["roi_signal"])
                if np.isfinite(value) and abs(value / reference_signal - 1.0) > threshold:
                    flags = _split_flags(row["qc_flags"])
                    flags.append("roi_signal_drift")
                    row["qc_flags"] = _join_flags(flags)
                    if row["analysis_status"] == "ok":
                        row["analysis_status"] = "warning"


def _result_fieldnames(calibrated: bool) -> list[str]:
    edge_field = "E0_eV" if calibrated else "edge_position_pixel"
    edge_unc_field = "E0_uncertainty_eV" if calibrated else "edge_position_uncertainty_pixel"
    delta_field = "delta_E0_eV" if calibrated else "delta_edge_position_pixel"
    return [
        "series_id",
        "sample_name",
        "sample_uid",
        "flatfield_uid",
        "hdf5_path",
        "flatfield_hdf5_path",
        "scan_table_timestamp",
        "frame_start",
        "frame_stop",
        "frame_count",
        "frame_timestamp_utc",
        "time_axis_source",
        "sequential_index",
        "elapsed_time_s",
        "roi_signal",
        "snr",
        "white_line_intensity",
        "white_line_uncertainty",
        "white_line_position",
        edge_field,
        edge_unc_field,
        delta_field,
        "bootstrap_valid_replicates",
        "qc_flags",
        "analysis_status",
        "processing_error",
    ]


def _result_csv_rows(results: Sequence[Mapping[str, Any]], calibrated: bool) -> list[dict[str, Any]]:
    edge_field = "E0_eV" if calibrated else "edge_position_pixel"
    edge_unc_field = "E0_uncertainty_eV" if calibrated else "edge_position_uncertainty_pixel"
    delta_field = "delta_E0_eV" if calibrated else "delta_edge_position_pixel"
    output: list[dict[str, Any]] = []
    for source in results:
        row = dict(source)
        row[edge_field] = row.pop("edge_position", math.nan)
        row[edge_unc_field] = row.pop("edge_position_uncertainty", math.nan)
        row[delta_field] = row.pop("delta_edge_position", math.nan)
        row.setdefault("processing_error", "")
        output.append(row)
    return output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_x(results: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, str]:
    elapsed = np.asarray([row.get("elapsed_time_s", math.nan) for row in results], dtype=float)
    if elapsed.size and np.all(np.isfinite(elapsed)):
        return elapsed, "Elapsed time from first frame (s)"
    return np.asarray([row.get("sequential_index", index) for index, row in enumerate(results)], dtype=float), "Sequential spectrum index (frame timestamps unavailable)"


def _plot_metric(
    path_png: Path,
    path_pdf: Path,
    results: Sequence[Mapping[str, Any]],
    *,
    value_key: str,
    uncertainty_key: str | None,
    ylabel: str,
    title: str,
) -> None:
    # Import lazily so table/metric-only consumers need not import a GUI stack.
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    x, xlabel = _plot_x(results)
    y = np.asarray([row.get(value_key, math.nan) for row in results], dtype=float)
    errors = (
        np.asarray([row.get(uncertainty_key, math.nan) for row in results], dtype=float)
        if uncertainty_key
        else np.full(y.shape, math.nan)
    )
    fatal = np.asarray(
        [bool(set(_split_flags(row.get("qc_flags", ""))) & _FATAL_METRIC_FLAGS) for row in results],
        dtype=bool,
    )
    warning = np.asarray(
        [bool(_split_flags(row.get("qc_flags", ""))) and not bad for row, bad in zip(results, fatal)],
        dtype=bool,
    )
    finite = np.isfinite(y)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    if not len(results):
        ax.text(0.5, 0.5, "No scan-table rows matched this series configuration.", ha="center", va="center", transform=ax.transAxes)
    else:
        normal = finite & ~fatal & ~warning
        for mask, marker, color, label in (
            (normal, "o", "#1f77b4", "valid"),
            (warning & finite, "o", "#e69f00", "QC warning"),
            (fatal & finite, "x", "#d62728", "QC failed"),
        ):
            if np.any(mask):
                valid_errors = mask & np.isfinite(errors) & (errors >= 0)
                no_errors = mask & ~valid_errors
                if np.any(valid_errors):
                    ax.errorbar(x[valid_errors], y[valid_errors], yerr=errors[valid_errors], fmt=marker, color=color, capsize=2.5, label=label)
                if np.any(no_errors):
                    ax.plot(x[no_errors], y[no_errors], linestyle="None", marker=marker, color=color, label=label if not np.any(valid_errors) else None)
        # Missing metric values have no ordinate; show their x locations at the
        # bottom of the axes once limits exist, rather than dropping the time.
        if np.any(~finite):
            ax.scatter(x[~finite], np.zeros(np.count_nonzero(~finite)), marker="x", color="#d62728", label="QC failed (metric NaN)", transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique: dict[str, Any] = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)
        ax.legend(unique.values(), unique.keys(), loc="best", frameon=False)
    ax.grid(True, alpha=0.25)
    fig.savefig(path_png, dpi=180)
    fig.savefig(path_pdf)
    plt.close(fig)


def _write_processed_npz(
    path: Path,
    spectra: Sequence[np.ndarray],
    smoothed: Sequence[np.ndarray],
    results: Sequence[Mapping[str, Any]],
    *,
    axis: np.ndarray | None,
    calibrated: bool,
) -> None:
    if spectra:
        spectra_array = np.vstack([np.asarray(row, dtype=np.float64)[None, :] for row in spectra])
        smoothed_array = np.vstack([np.asarray(row, dtype=np.float64)[None, :] for row in smoothed])
        axis_array = np.asarray(axis, dtype=np.float64) if axis is not None else np.arange(spectra_array.shape[1], dtype=np.float64)
    else:
        spectra_array = np.empty((0, 0), dtype=np.float64)
        smoothed_array = np.empty((0, 0), dtype=np.float64)
        axis_array = np.empty((0,), dtype=np.float64)
    np.savez_compressed(
        path,
        normalized_spectra=spectra_array,
        metric_smoothed_spectra=smoothed_array,
        spectral_axis=axis_array,
        spectral_axis_unit=np.asarray("eV" if calibrated else "pixel"),
        sample_uid=np.asarray([str(row.get("sample_uid", "")) for row in results], dtype="U64"),
        frame_start=np.asarray([row.get("frame_start", math.nan) for row in results], dtype=float),
        frame_stop=np.asarray([row.get("frame_stop", math.nan) for row in results], dtype=float),
        elapsed_time_s=np.asarray([row.get("elapsed_time_s", math.nan) for row in results], dtype=float),
        time_axis_source=np.asarray([str(row.get("time_axis_source", "")) for row in results], dtype="U64"),
    )


def _write_qc_report(
    path: Path,
    config: Mapping[str, Any],
    manifest: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    *,
    calibrated: bool,
    calibration_source: str,
) -> None:
    flag_counts = {flag: 0 for flag in _REQUIRED_QC_FLAGS}
    other_counts: dict[str, int] = {}
    for row in results:
        for flag in _split_flags(row.get("qc_flags", "")):
            if flag in flag_counts:
                flag_counts[flag] += 1
            else:
                other_counts[flag] = other_counts.get(flag, 0) + 1
    timestamp_sources = sorted({str(row.get("time_axis_source", "")) for row in results if row.get("time_axis_source")})
    lines = [
        f"# {config['series_id']} Pt L3-edge XANES time-series QC report",
        "",
        "## Processing contract",
        "",
        f"- Scan-table rows selected by regex: `{config['sample_name_regex']}`",
        "- HDF5 selection: exact `<sample_uid>.h5` and `<flatfield_uid>.h5` only; no alias or nearest-file fallback.",
        f"- Fixed ROI weighting: `{config['roi_weighting']}`; interactive editor disabled by this batch workflow.",
        f"- Frame bin size: `{config['frame_bin_size']}`; drop incomplete final bin: `{bool(config['drop_incomplete_bins'])}`.",
        f"- Normalization: `{config['normalization']['mode']}` pre={tuple(config['normalization']['pre_edge_window'])}, post={tuple(config['normalization']['post_edge_window'])}.",
        f"- Spatial median filter: `{config['median_size']}x{config['median_size']}`; spectral SG: window={config['metrics']['savgol_window']}, polyorder={config['metrics']['savgol_polyorder']}.",
        f"- White-line definition: fixed {config['metrics']['window_unit']} window {tuple(config['metrics']['white_line_window'])}, local quadratic peak height.",
        f"- Edge definition: maximum first derivative in fixed {config['metrics']['window_unit']} window {tuple(config['metrics']['edge_search_window'])}, local quadratic refinement.",
        "",
        "## Counts",
        "",
        f"- Manifest rows: {len(manifest)}",
        f"- Time-point rows: {len(results)}",
        f"- Frame-time sources: {', '.join(timestamp_sources) if timestamp_sources else 'none'}",
        f"- Energy calibration: {'validated; eV outputs' if calibrated else 'not available; detector-pixel outputs only'} ({calibration_source})",
        "",
        "## QC flags",
        "",
    ]
    lines.extend(f"- `{flag}`: {count}" for flag, count in flag_counts.items())
    lines.extend(f"- `{flag}`: {count}" for flag, count in sorted(other_counts.items()))
    lines.extend(
        [
            "",
            "## Interpretation notes",
            "",
            "- Rows are never deleted automatically. Metric failures remain as `NaN` with their QC flag.",
            "- Edge shifts are referenced to the first valid measured time point; no spectrum-to-spectrum energy alignment was applied.",
            "- Bootstrap error bars are written only when resampling frames within a bin produced at least two valid estimates.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def analyze_series(config: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Run one configured XANES time-series analysis and write all artifacts."""

    cfg = resolve_config(config)
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    series_id = str(cfg["series_id"])
    manifest = build_series_manifest(cfg)
    manifest_path = output_dir / f"{series_id}_series_manifest.csv"
    manifest_fields = [
        "series_id", "series_scan_index", "sample_name", "sample_uid", "scan_id", "scan_table_timestamp",
        "flatfield_name", "flatfield_uid", "hdf5_path", "flatfield_hdf5_path", "hdf5_exact_name",
        "flatfield_hdf5_exact_name", "manifest_qc_flags",
    ]
    _write_csv(manifest_path, manifest, manifest_fields)

    roi = load_roi_json(cfg["roi_json_path"])
    all_results: list[dict[str, Any]] = []
    all_spectra: list[np.ndarray] = []
    all_smoothed: list[np.ndarray] = []
    axis: np.ndarray | None = None
    calibrated = False
    calibration_source = "no_validated_energy_calibration"
    sequential = 0
    for manifest_row in manifest:
        rows, spectra, smoothed, row_calibrated, row_calibration_source = _process_manifest_row(
            manifest_row,
            cfg,
            roi,
            sequential_start=sequential,
        )
        all_results.extend(rows)
        all_spectra.extend(spectra)
        all_smoothed.extend(smoothed)
        sequential += len(rows)
        if row_calibrated:
            calibrated = True
            calibration_source = row_calibration_source
            if spectra and axis is None:
                # The axis is reconstructed deterministically from the config;
                # all series entries must use the same calibration configuration.
                width = int(np.asarray(spectra[0]).size)
                mode = str(cfg["energy_calibration"].get("mode", "none")).lower()
                if mode == "linear":
                    axis = float(cfg["energy_calibration"]["intercept_eV"]) + float(cfg["energy_calibration"]["slope_eV_per_pixel"]) * np.arange(width)
        elif calibration_source == "no_validated_energy_calibration":
            calibration_source = row_calibration_source

    _apply_time_and_qc_postprocessing(all_results, cfg)
    if all_spectra and axis is None:
        axis = np.arange(np.asarray(all_spectra[0]).size, dtype=np.float64)

    result_rows = _result_csv_rows(all_results, calibrated)
    result_path = output_dir / f"{series_id}_XANES_time_series_results.csv"
    _write_csv(result_path, result_rows, _result_fieldnames(calibrated))
    npz_path = output_dir / f"{series_id}_processed_spectra.npz"
    _write_processed_npz(npz_path, all_spectra, all_smoothed, all_results, axis=axis, calibrated=calibrated)

    effective_config = dict(cfg)
    effective_config["interactive_roi_editor"] = False
    effective_config["calibration_output_unit"] = "eV" if calibrated else "pixel"
    effective_config["calibration_source"] = calibration_source
    config_path = output_dir / f"{series_id}_analysis_config.json"
    config_path.write_text(json.dumps(_jsonable(effective_config), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    qc_path = output_dir / f"{series_id}_QC_report.md"
    _write_qc_report(qc_path, cfg, manifest, all_results, calibrated=calibrated, calibration_source=calibration_source)

    wl_png = output_dir / f"{series_id}_white_line_vs_time.png"
    wl_pdf = output_dir / f"{series_id}_white_line_vs_time.pdf"
    _plot_metric(
        wl_png, wl_pdf, all_results,
        value_key="white_line_intensity",
        uncertainty_key="white_line_uncertainty",
        ylabel="Normalized white-line intensity",
        title=f"{series_id}: Pt L3 white-line intensity",
    )
    edge_stub = "edge_position" if calibrated else "edge_position_pixel"
    edge_ylabel = "E₀ (eV)" if calibrated else "Edge position (detector pixel)"
    edge_png = output_dir / f"{series_id}_{edge_stub}_vs_time.png"
    edge_pdf = output_dir / f"{series_id}_{edge_stub}_vs_time.pdf"
    _plot_metric(
        edge_png, edge_pdf, all_results,
        value_key="edge_position",
        uncertainty_key="edge_position_uncertainty",
        ylabel=edge_ylabel,
        title=f"{series_id}: Pt L3 absorption-edge position",
    )
    delta_stub = "delta_E0" if calibrated else "delta_edge_position_pixel"
    delta_ylabel = "ΔE₀ (eV)" if calibrated else "Δ edge position (detector pixel)"
    delta_png = output_dir / f"{series_id}_{delta_stub}_vs_time.png"
    delta_pdf = output_dir / f"{series_id}_{delta_stub}_vs_time.pdf"
    _plot_metric(
        delta_png, delta_pdf, all_results,
        value_key="delta_edge_position",
        uncertainty_key="edge_position_uncertainty",
        ylabel=delta_ylabel,
        title=f"{series_id}: Pt L3 edge shift from first valid point",
    )

    return {
        "series_id": series_id,
        "manifest_rows": len(manifest),
        "time_point_rows": len(all_results),
        "calibrated": calibrated,
        "calibration_source": calibration_source,
        "output_dir": str(output_dir),
        "files": {
            "manifest": str(manifest_path),
            "results": str(result_path),
            "processed_spectra": str(npz_path),
            "config": str(config_path),
            "qc_report": str(qc_path),
            "white_line_png": str(wl_png),
            "white_line_pdf": str(wl_pdf),
            "edge_png": str(edge_png),
            "edge_pdf": str(edge_pdf),
            "delta_edge_png": str(delta_png),
            "delta_edge_pdf": str(delta_pdf),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Pt L3-edge XANES time-series analysis")
    parser.add_argument("config", help="Path to analysis JSON configuration")
    args = parser.parse_args(argv)
    outcome = analyze_series(args.config)
    print(json.dumps(_jsonable(outcome), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI wrapper
    raise SystemExit(main())
