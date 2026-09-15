"""Reproducible time-series analysis for dispersive XANES scans.

The image-to-spectrum extraction in this module deliberately follows the
``run_preview_20260420.ipynb`` workflow:

* average the flatfield frames;
* apply the spatial median filter to each sample frame;
* average the requested frames in *image* space;
* calculate ``log(flatfield / sample)``;
* extract the spectrum with the shared tilted-band ROI weights; and
* use the notebook's fixed edge-step normalisation windows.

It adds manifest construction, timestamp-aware frame binning, Pt white-line
and absorption-edge metrics, bootstrap uncertainty estimates, QC retention,
and publication-ready time-series plots.  It never searches for an
alternative HDF5 file: a scan UID always maps to ``<data_dir>/<uid>.h5``.

Run from the repository root, for example::

    python xanes_time_series.py --config D:\\path\\UFIS30_config.json

The configuration is JSON so that a series can be moved from UFIS30 to
UFIS40/UFIS48 without changing code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Keep the plugin import before h5py, exactly as the preview notebook does.
try:  # pragma: no cover - availability depends on the executing environment
    import hdf5plugin  # noqa: F401
except Exception:  # noqa: BLE001
    pass

import h5py
import matplotlib
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # Package import (``python -m Dispersive_XAS.xanes_time_series``).
    from .core.roi import load_roi_json
except ImportError:  # Direct script invocation from the repository root.
    from core.roi import load_roi_json


EPICS_UNIX_OFFSET = 631_152_000
SCAN_LINE_RE = re.compile(
    r"^\s*(?P<idx>-?\d+)\s+"
    r"(?P<scan_id>\d+)\s+"
    r"(?P<time>\S+)\s+"
    r"(?P<sample_name>.+?)\s+"
    r"(?P<uid>[0-9a-fA-F-]{36})\s*$"
)

FATAL_QC_FLAGS = {
    "missing_h5",
    "missing_flatfield",
    "normalization_failed",
    "white_line_fit_failed",
    "edge_fit_failed",
    "h5_read_failed",
    "roi_load_failed",
}


def prepare_preview_roi_weights(
    shape: tuple[int, int],
    row_range: tuple[int, int] | None = None,
    roi: Mapping[str, Any] | None = None,
    dtype: np.dtype | type = np.float32,
) -> tuple[dict[str, Any], tuple[int, int], np.ndarray, np.ndarray]:
    """Return the exact boolean tilted-band weights used by the preview copy.

    The current package ROI implementation uses fractional anti-aliased
    weights. The supplied preview source instead creates a boolean mask, so
    this compatibility function preserves its detector-to-spectrum extraction
    without opening the ROI editor.
    """

    height, width = (int(shape[0]), int(shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("ROI shape must have positive height and width")
    spec = dict(roi or {})
    if "roi" in spec and isinstance(spec["roi"], Mapping):
        spec = dict(spec["roi"])
    kind = str(spec.get("kind", "row_range"))
    bounds = spec.get(
        "row_bounds",
        row_range
        if row_range is not None
        else (spec.get("row_start", 0), spec.get("row_stop", height)),
    )
    if bounds is None:
        bounds = (0, height)
    if len(bounds) != 2:
        raise ValueError("ROI row bounds must contain two values")
    r0, r1 = sorted((int(bounds[0]), int(bounds[1])))
    r0 = max(0, min(r0, height - 1))
    r1 = max(r0 + 1, min(r1, height))

    rows = np.arange(height, dtype=float)[:, None]
    if kind == "tilted_band":
        center0 = float(spec["center_row_at_col0"])
        slope = float(spec["slope_per_col"])
        half_width = float(spec["half_width"])
        cols = np.arange(width, dtype=float)[None, :]
        center = center0 + slope * cols
        mask = (rows >= center - half_width) & (
            rows < center + half_width + 1.0
        )
    else:
        mask = (rows >= r0) & (rows < r1)
        mask = np.broadcast_to(mask, (height, width))
    row_weights = mask[r0:r1, :].astype(dtype, copy=False)
    col_weight_sum = np.clip(
        row_weights.sum(axis=0, keepdims=True), 1.0, None
    ).astype(dtype, copy=False)
    return spec, (r0, r1), row_weights, col_weight_sum


class _NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder for NumPy scalar values used in resolved configurations."""

    def default(self, obj: Any) -> Any:  # noqa: D401
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def default_config() -> dict[str, Any]:
    """Return a documented, detector-pixel configuration template.

    The default numerical extraction settings match the packaged preview
    notebook.  The Pt feature windows are intentionally configuration values
    rather than series-specific constants in code.
    """

    return {
        "series_id": "UFIS30",
        "sample_name_regex": "UFIS30",
        "scan_table_path": "scan_Pt_full_original_copy.txt",
        "data_dir": "raw_data/20260420_Chen_raw_lambda",
        "output_dir": "2.Data_XAS/1.UFIS30",
        "roi_json_path": "saved_rois/roi.json",
        "flatfield_uid_override": None,
        "h5_dataset_path": "/entry/data/data",
        "frame_bin_size": 5,
        "include_incomplete_final_bin": True,
        "median_size": 3,
        "normalization": {
            "mode": "edge_step",
            "pre_edge_pixel": [81, 110],
            "post_edge_pixel": [280, 300],
            "minimum_step": 1.0e-6,
        },
        "feature_smoothing": {
            "method": "savgol",
            "window_length": 11,
            "polyorder": 2,
        },
        "feature_windows": {
            "white_line_pixel": [150, 220],
            "edge_pixel": [145, 180],
        },
        "quadratic_half_window": 3,
        "derivative_peak_prominence_fraction": 0.35,
        "minimum_snr": 5.0,
        "roi_signal_drift_fraction": 0.30,
        "roi_signal_reference_bins": 10,
        "bootstrap_samples": 50,
        "bootstrap_min_frames": 3,
        "random_seed": 20260420,
        "energy_calibration": {
            "mode": "none",
            "model_path": None,
            "coefficients": None,
            "validated": False,
            "max_rmse_eV": 1.0,
        },
    }


def _deep_merge(defaults: Mapping[str, Any], supplied: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(defaults)
    for key, value in supplied.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate an analysis configuration JSON file."""

    config_path = Path(path).expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Analysis configuration must be a JSON object.")
    config = _deep_merge(default_config(), payload)
    config["_config_path"] = str(config_path)
    return validate_config(config)


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate values that affect every spectrum in a series."""

    cfg = dict(config)
    required = ("series_id", "scan_table_path", "data_dir", "output_dir", "roi_json_path")
    missing = [key for key in required if not str(cfg.get(key, "")).strip()]
    if missing:
        raise ValueError(f"Missing required configuration fields: {', '.join(missing)}")

    cfg["frame_bin_size"] = int(cfg["frame_bin_size"])
    if cfg["frame_bin_size"] < 1:
        raise ValueError("frame_bin_size must be >= 1")
    cfg["median_size"] = int(cfg["median_size"])
    if cfg["median_size"] < 0:
        raise ValueError("median_size must be >= 0")
    if cfg["median_size"] > 1 and cfg["median_size"] % 2 == 0:
        raise ValueError("median_size must be odd when filtering is enabled")

    norm = dict(cfg["normalization"])
    if norm.get("mode") not in {"edge_step", "min_max"}:
        raise ValueError("normalization.mode must be 'edge_step' or 'min_max'")
    for key in ("pre_edge_pixel", "post_edge_pixel"):
        if key not in norm or len(norm[key]) != 2:
            raise ValueError(f"normalization.{key} must be a two-value pixel range")
        lo, hi = (int(norm[key][0]), int(norm[key][1]))
        if hi <= lo:
            raise ValueError(f"normalization.{key} must have positive width")
        norm[key] = [lo, hi]
    norm["minimum_step"] = float(norm.get("minimum_step", 1.0e-6))
    cfg["normalization"] = norm

    smoothing = dict(cfg["feature_smoothing"])
    if smoothing.get("method") not in {"none", "savgol"}:
        raise ValueError("feature_smoothing.method must be 'none' or 'savgol'")
    smoothing["window_length"] = int(smoothing.get("window_length", 1))
    smoothing["polyorder"] = int(smoothing.get("polyorder", 0))
    if smoothing["method"] == "savgol":
        if smoothing["window_length"] < 3 or smoothing["window_length"] % 2 == 0:
            raise ValueError("feature_smoothing.window_length must be an odd integer >= 3")
        if smoothing["polyorder"] < 0 or smoothing["polyorder"] >= smoothing["window_length"]:
            raise ValueError("feature_smoothing.polyorder must be below window_length")
    cfg["feature_smoothing"] = smoothing

    windows = dict(cfg["feature_windows"])
    for pixel_key, energy_key in (
        ("white_line_pixel", "white_line_eV"),
        ("edge_pixel", "edge_eV"),
    ):
        if pixel_key not in windows and energy_key not in windows:
            raise ValueError(
                f"feature_windows needs {pixel_key!r} or {energy_key!r}"
            )
        for key in (pixel_key, energy_key):
            if key not in windows:
                continue
            lo, hi = (float(windows[key][0]), float(windows[key][1]))
            if hi <= lo:
                raise ValueError(f"feature_windows.{key} must have positive width")
            windows[key] = [lo, hi]
    cfg["feature_windows"] = windows

    cfg["quadratic_half_window"] = int(cfg["quadratic_half_window"])
    if cfg["quadratic_half_window"] < 1:
        raise ValueError("quadratic_half_window must be >= 1")
    cfg["bootstrap_samples"] = int(cfg.get("bootstrap_samples", 0))
    cfg["bootstrap_min_frames"] = int(cfg.get("bootstrap_min_frames", 3))
    cfg["random_seed"] = int(cfg.get("random_seed", 0))
    return cfg


def parse_scan_table(path: str | Path) -> list[dict[str, Any]]:
    """Parse the line-station scan table without deduplicating sample names."""

    table_path = Path(path).expanduser()
    entries: list[dict[str, Any]] = []
    for line_no, line in enumerate(table_path.read_text(encoding="utf-8").splitlines(), start=1):
        match = SCAN_LINE_RE.match(line)
        if match is None:
            continue
        entry = match.groupdict()
        entry["idx"] = int(entry["idx"])
        entry["scan_id"] = int(entry["scan_id"])
        entry["sample_uid"] = entry.pop("uid").lower()
        entry["scan_time"] = datetime.strptime(entry.pop("time"), "%Y-%m-%d:%H-%M")
        entry["source_line"] = line_no
        entries.append(entry)
    return entries


def is_flatfield_entry(entry: Mapping[str, Any]) -> bool:
    """Use the same sample-name classification as the preview notebook."""

    return "flatfield" in str(entry["sample_name"]).lower()


def select_flatfield_entry(
    sample_entry: Mapping[str, Any],
    flatfield_entries: Sequence[Mapping[str, Any]],
    flatfield_uid_override: str | None = None,
) -> Mapping[str, Any] | None:
    """Return a single scan-table flatfield, preferring an explicit UID."""

    if flatfield_uid_override:
        wanted = str(flatfield_uid_override).lower()
        selected = next((entry for entry in flatfield_entries if entry["sample_uid"] == wanted), None)
        if selected is None:
            raise ValueError(f"flatfield_uid_override={flatfield_uid_override!r} is not a flatfield table entry")
        return selected
    if not flatfield_entries:
        return None
    return min(
        flatfield_entries,
        key=lambda entry: abs((sample_entry["scan_time"] - entry["scan_time"]).total_seconds()),
    )


def _uid_h5_path(data_dir: str | Path, uid: str) -> Path:
    """Construct the only allowed HDF5 path for a scan or flatfield UID."""

    return Path(data_dir).expanduser() / f"{str(uid).lower()}.h5"


def build_series_manifest(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build one manifest row per matching UID, including missing-file QC flags."""

    entries = parse_scan_table(config["scan_table_path"])
    matcher = re.compile(str(config.get("sample_name_regex") or re.escape(str(config["series_id"]))), re.IGNORECASE)
    samples = [entry for entry in entries if not is_flatfield_entry(entry) and matcher.search(entry["sample_name"])]
    samples.sort(key=lambda entry: (entry["scan_time"], entry["source_line"]))
    flatfields = [entry for entry in entries if is_flatfield_entry(entry)]
    data_dir = Path(config["data_dir"]).expanduser()

    manifest: list[dict[str, Any]] = []
    for sample in samples:
        flags: list[str] = []
        selected_flat = select_flatfield_entry(
            sample,
            flatfields,
            flatfield_uid_override=config.get("flatfield_uid_override"),
        )
        h5_path = _uid_h5_path(data_dir, sample["sample_uid"])
        h5_exists = h5_path.is_file() and not h5_path.is_symlink()
        if not h5_exists:
            flags.append("missing_h5")

        flat_uid = ""
        flat_path = ""
        flat_exists = False
        if selected_flat is None:
            flags.append("missing_flatfield")
        else:
            flat_uid = str(selected_flat["sample_uid"])
            selected_path = _uid_h5_path(data_dir, flat_uid)
            flat_path = str(selected_path)
            flat_exists = selected_path.is_file() and not selected_path.is_symlink()
            if not flat_exists:
                flags.append("missing_flatfield")

        manifest.append(
            {
                "series_id": str(config["series_id"]),
                "sample_name": sample["sample_name"],
                "sample_uid": sample["sample_uid"],
                "sample_scan_id": sample["scan_id"],
                "sample_idx": sample["idx"],
                "sample_scan_time": sample["scan_time"].isoformat(timespec="minutes"),
                "flatfield_uid": flat_uid,
                "flatfield_sample_name": "" if selected_flat is None else selected_flat["sample_name"],
                "flatfield_scan_time": "" if selected_flat is None else selected_flat["scan_time"].isoformat(timespec="minutes"),
                "h5_path": str(h5_path),
                "h5_exists": bool(h5_exists),
                "flatfield_h5_path": flat_path,
                "flatfield_h5_exists": bool(flat_exists),
                "qc_flags": _join_flags(flags),
            }
        )
    return manifest


def _join_flags(flags: Iterable[str]) -> str:
    return ";".join(sorted({str(flag) for flag in flags if flag}))


def _split_flags(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        return [flag for flag in value.split(";") if flag]
    return [str(flag) for flag in value if flag]


def _timestamp_dataset(group: h5py.File | h5py.Group, name: str) -> np.ndarray | None:
    path = name.lstrip("/")
    if path not in group:
        return None
    values = np.asarray(group[path], dtype=float).reshape(-1)
    return values


def load_frame_timestamps(h5: h5py.File, n_frames: int) -> tuple[np.ndarray | None, str | None]:
    """Return reliable Unix timestamps for every frame, when the HDF5 provides them.

    ``NDArrayEpicsTSSec`` plus nanoseconds is preferred.  ``NDArrayTimeStamp``
    is the next option and uses the EPICS-to-Unix offset used by the notebook.
    No estimate is manufactured from scan-table timestamps.
    """

    base = "entry/instrument/NDAttributes"
    sec = _timestamp_dataset(h5, f"{base}/NDArrayEpicsTSSec")
    nsec = _timestamp_dataset(h5, f"{base}/NDArrayEpicsTSnSec")
    if sec is not None and nsec is not None and len(sec) == n_frames and len(nsec) == n_frames:
        values = sec + nsec * 1.0e-9 + EPICS_UNIX_OFFSET
        source = "frame_timestamp_epics_sec_nsec"
    else:
        raw = _timestamp_dataset(h5, f"{base}/NDArrayTimeStamp")
        if raw is None or len(raw) != n_frames:
            return None, None
        values = raw + EPICS_UNIX_OFFSET
        source = "frame_timestamp_epics"

    if not np.all(np.isfinite(values)):
        return None, None
    if n_frames > 1:
        diffs = np.diff(values)
        if np.any(diffs < 0) or not np.any(diffs > 0):
            return None, None
    return values.astype(float, copy=False), source


def _range_indices(window: Sequence[float], axis: np.ndarray) -> np.ndarray:
    lo, hi = sorted((float(window[0]), float(window[1])))
    return np.flatnonzero((axis >= lo) & (axis <= hi))


def _normalization_indices(window: Sequence[int], width: int) -> np.ndarray:
    lo, hi = sorted((int(window[0]), int(window[1])))
    lo = max(0, lo)
    hi = min(width, hi)
    if hi <= lo:
        return np.empty(0, dtype=int)
    return np.arange(lo, hi, dtype=int)


def normalize_spectrum(raw_spectrum: np.ndarray, normalization: Mapping[str, Any]) -> tuple[np.ndarray | None, dict[str, float]]:
    """Apply the preview notebook's fixed per-spectrum normalisation."""

    spectrum = np.asarray(raw_spectrum, dtype=float)
    width = spectrum.size
    pre_idx = _normalization_indices(normalization["pre_edge_pixel"], width)
    post_idx = _normalization_indices(normalization["post_edge_pixel"], width)
    if not len(pre_idx) or not len(post_idx):
        return None, {"pre_level": math.nan, "post_level": math.nan, "step": math.nan}

    pre_level = float(np.nanmean(spectrum[pre_idx]))
    post_level = float(np.nanmean(spectrum[post_idx]))
    step = post_level - pre_level
    if not (np.isfinite(pre_level) and np.isfinite(post_level) and np.isfinite(step)):
        return None, {"pre_level": pre_level, "post_level": post_level, "step": step}

    mode = str(normalization.get("mode", "edge_step"))
    if mode == "edge_step":
        if abs(step) < float(normalization.get("minimum_step", 1.0e-6)):
            return None, {"pre_level": pre_level, "post_level": post_level, "step": step}
        normalised = (spectrum - pre_level) / step
    else:
        reference = spectrum[pre_idx]
        low, high = float(np.nanmin(reference)), float(np.nanmax(reference))
        if not (np.isfinite(low) and np.isfinite(high) and high > low):
            return None, {"pre_level": pre_level, "post_level": post_level, "step": step}
        normalised = (spectrum - low) / (high - low)

    normalised[~np.isfinite(normalised)] = np.nan
    return normalised, {"pre_level": pre_level, "post_level": post_level, "step": step}


def smooth_spectrum(spectrum: np.ndarray, smoothing: Mapping[str, Any]) -> np.ndarray | None:
    """Apply the fixed feature-analysis smoothing setting, if configured."""

    values = np.asarray(spectrum, dtype=float)
    if not np.all(np.isfinite(values)):
        return None
    if smoothing.get("method") == "none":
        return values.copy()
    window = int(smoothing["window_length"])
    polyorder = int(smoothing["polyorder"])
    if values.size < window:
        return None
    return savgol_filter(values, window_length=window, polyorder=polyorder, mode="interp")


def _quadratic_peak(
    axis: np.ndarray,
    values: np.ndarray,
    peak_index: int,
    half_window: int,
    allowed_indices: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Fit a local concave quadratic and return its vertex and height."""

    if allowed_indices is None:
        start = max(0, int(peak_index) - int(half_window))
        stop = min(len(axis), int(peak_index) + int(half_window) + 1)
        indices = np.arange(start, stop, dtype=int)
    else:
        allowed = np.asarray(allowed_indices, dtype=int)
        found = np.flatnonzero(allowed == int(peak_index))
        if found.size != 1:
            return None
        start = int(found[0]) - int(half_window)
        stop = int(found[0]) + int(half_window) + 1
        if start < 0 or stop > allowed.size:
            return None
        indices = allowed[start:stop]
    x = np.asarray(axis[indices], dtype=float)
    y = np.asarray(values[indices], dtype=float)
    if x.size < 3 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    try:
        a, b, c = np.polyfit(x, y, 2)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(a) or a >= 0:
        return None
    vertex = float(-b / (2.0 * a))
    spacing = float(np.nanmedian(np.abs(np.diff(x)))) if x.size > 1 else 0.0
    tolerance = max(spacing, np.finfo(float).eps)
    if vertex < float(np.min(x)) - tolerance or vertex > float(np.max(x)) + tolerance:
        return None
    height = float(a * vertex * vertex + b * vertex + c)
    if not np.isfinite(height):
        return None
    return vertex, height


def _feature_windows(
    config: Mapping[str, Any],
    pixel_axis: np.ndarray,
    axis: np.ndarray,
    calibrated: bool,
) -> tuple[np.ndarray, np.ndarray]:
    windows = config["feature_windows"]
    if calibrated and "white_line_eV" in windows and "edge_eV" in windows:
        return (
            _range_indices(windows["white_line_eV"], axis),
            _range_indices(windows["edge_eV"], axis),
        )
    if "white_line_pixel" in windows and "edge_pixel" in windows:
        return (
            _range_indices(windows["white_line_pixel"], pixel_axis),
            _range_indices(windows["edge_pixel"], pixel_axis),
        )
    else:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)


def measure_xanes_features(
    normalised_spectrum: np.ndarray,
    config: Mapping[str, Any],
    energy_axis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure a fixed-window white line and derivative-maximum edge position.

    The edge is explicitly defined as ``argmax(d(mu_norm)/d(axis))``.  A local
    quadratic is only used to refine that derivative maximum; the derivative
    is never solved for zero.
    """

    flags: list[str] = []
    smoothed = smooth_spectrum(normalised_spectrum, config["feature_smoothing"])
    if smoothed is None:
        return {
            "white_line_intensity": math.nan,
            "edge_position": math.nan,
            "smoothed_spectrum": np.full_like(np.asarray(normalised_spectrum, dtype=float), np.nan),
            "flags": ["white_line_fit_failed", "edge_fit_failed"],
        }

    pixel_axis = np.arange(smoothed.size, dtype=float)
    calibrated = energy_axis is not None
    if calibrated:
        raw_axis = np.asarray(energy_axis, dtype=float)
        if raw_axis.shape != pixel_axis.shape or not np.all(np.isfinite(raw_axis)):
            calibrated = False
            axis = pixel_axis
        else:
            order = np.argsort(raw_axis)
            axis = raw_axis[order]
            smoothed = smoothed[order]
            pixel_axis = pixel_axis[order]
    else:
        axis = pixel_axis

    if axis.size < 4 or np.any(np.diff(axis) <= 0):
        return {
            "white_line_intensity": math.nan,
            "edge_position": math.nan,
            "smoothed_spectrum": smoothed,
            "flags": ["white_line_fit_failed", "edge_fit_failed"],
        }

    white_indices, edge_indices = _feature_windows(
        config, pixel_axis, axis, calibrated
    )
    white_line = math.nan
    if len(white_indices) < 3:
        flags.append("white_line_fit_failed")
    else:
        local = white_indices[int(np.nanargmax(smoothed[white_indices]))]
        fitted = _quadratic_peak(
            axis,
            smoothed,
            int(local),
            int(config["quadratic_half_window"]),
            white_indices,
        )
        if fitted is None:
            flags.append("white_line_fit_failed")
        else:
            _white_position, white_line = fitted

    edge_position = math.nan
    if len(edge_indices) < 3:
        flags.append("edge_fit_failed")
    else:
        derivative = np.gradient(smoothed, axis)
        derivative_window = derivative[edge_indices]
        best = edge_indices[int(np.nanargmax(derivative_window))]
        fitted = _quadratic_peak(
            axis,
            derivative,
            int(best),
            int(config["quadratic_half_window"]),
            edge_indices,
        )
        if fitted is None:
            flags.append("edge_fit_failed")
        else:
            edge_position, _derivative_height = fitted

        positive_max = float(np.nanmax(derivative_window))
        if np.isfinite(positive_max) and positive_max > 0:
            prominence = positive_max * float(config["derivative_peak_prominence_fraction"])
            peaks, _ = find_peaks(derivative_window, prominence=prominence)
            if len(peaks) > 1:
                flags.append("multiple_derivative_peaks")

    return {
        "white_line_intensity": float(white_line),
        "edge_position": float(edge_position),
        "smoothed_spectrum": smoothed,
        "flags": flags,
    }


def _estimate_snr(raw_spectrum: np.ndarray, normalization: Mapping[str, Any]) -> float:
    pre_idx = _normalization_indices(normalization["pre_edge_pixel"], len(raw_spectrum))
    if len(pre_idx) < 4:
        return math.nan
    pre = np.asarray(raw_spectrum, dtype=float)[pre_idx]
    noise = np.median(np.abs(np.diff(pre) - np.median(np.diff(pre)))) / 0.67448975 / math.sqrt(2.0)
    step = abs(float(np.nanmean(raw_spectrum[_normalization_indices(normalization["post_edge_pixel"], len(raw_spectrum))])) - float(np.nanmean(pre)))
    if not (np.isfinite(noise) and np.isfinite(step)):
        return math.nan
    return float(step / max(noise, np.finfo(float).eps))


def _make_energy_axis(config: Mapping[str, Any], width: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load only an explicitly validated existing pixel-to-energy calibration."""

    calibration = dict(config.get("energy_calibration", {}))
    if str(calibration.get("mode", "none")).lower() == "none":
        return None, {"available": False, "reason": "energy_calibration_missing"}

    payload: dict[str, Any] = {}
    model_path = calibration.get("model_path")
    try:
        if model_path:
            path = Path(model_path).expanduser()
            if not path.is_file():
                return None, {"available": False, "reason": "energy_calibration_missing"}
            payload = json.loads(path.read_text(encoding="utf-8"))
        coefficients = calibration.get("coefficients", payload.get("coef"))
        if coefficients is None:
            return None, {"available": False, "reason": "energy_calibration_missing"}
        coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
        if coefficients.size < 2 or not np.all(np.isfinite(coefficients)):
            return None, {"available": False, "reason": "energy_calibration_missing"}
        rmse = calibration.get("rmse_eV", payload.get("rmse"))
        direct_validated = bool(calibration.get("validated", False))
        max_rmse = float(calibration.get("max_rmse_eV", 1.0))
        if not direct_validated:
            if rmse is None or not np.isfinite(float(rmse)) or float(rmse) > max_rmse:
                return None, {"available": False, "reason": "energy_calibration_missing"}
        energy = np.polyval(coefficients, np.arange(width, dtype=float))
        delta = np.diff(energy)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None, {"available": False, "reason": "energy_calibration_missing"}
    if not np.all(np.isfinite(energy)) or not (np.all(delta > 0) or np.all(delta < 0)):
        return None, {"available": False, "reason": "energy_calibration_missing"}
    return energy, {
        "available": True,
        "coefficients": coefficients.tolist(),
        "rmse_eV": None if rmse is None else float(rmse),
        "source": str(model_path) if model_path else "validated_coefficients",
    }


def _extract_normalised_spectrum(
    filtered_frames: np.ndarray,
    flat_average: np.ndarray,
    row_weights: np.ndarray,
    col_weight_sum: np.ndarray,
    normalization: Mapping[str, Any],
) -> tuple[np.ndarray | None, np.ndarray, dict[str, float]]:
    """Use the preview workflow's image-space binning and tilted ROI extraction."""

    grouped = np.asarray(filtered_frames, dtype=np.float32).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mux = np.log(np.asarray(flat_average, dtype=np.float32) / grouped)
    mux[~np.isfinite(mux)] = 0.0
    raw_spectrum = (mux * row_weights).sum(axis=0) / col_weight_sum.reshape(-1)
    normalised, norm_info = normalize_spectrum(raw_spectrum, normalization)
    return normalised, np.asarray(raw_spectrum, dtype=float), norm_info


def _bootstrap_features(
    filtered_frames: np.ndarray,
    flat_average: np.ndarray,
    row_weights: np.ndarray,
    col_weight_sum: np.ndarray,
    config: Mapping[str, Any],
    energy_axis: np.ndarray | None,
    seed: int,
) -> tuple[float, float]:
    """Bootstrap within a real frame bin; return NaN when the bin has no basis."""

    n_frames = int(filtered_frames.shape[0])
    n_boot = int(config["bootstrap_samples"])
    if n_boot < 2 or n_frames < int(config["bootstrap_min_frames"]):
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    white_values: list[float] = []
    edge_values: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_frames, size=n_frames)
        normalised, _raw, _info = _extract_normalised_spectrum(
            filtered_frames[draw],
            flat_average,
            row_weights,
            col_weight_sum,
            config["normalization"],
        )
        if normalised is None:
            continue
        measured = measure_xanes_features(normalised, config, energy_axis=energy_axis)
        if np.isfinite(measured["white_line_intensity"]):
            white_values.append(float(measured["white_line_intensity"]))
        if np.isfinite(measured["edge_position"]):
            edge_values.append(float(measured["edge_position"]))

    white_unc = float(np.std(white_values, ddof=1)) if len(white_values) >= 2 else math.nan
    edge_unc = float(np.std(edge_values, ddof=1)) if len(edge_values) >= 2 else math.nan
    return white_unc, edge_unc


def _safe_timestamp_iso(unix_seconds: float) -> str:
    return datetime.fromtimestamp(float(unix_seconds), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _record_template(manifest_row: Mapping[str, Any], use_energy: bool) -> dict[str, Any]:
    record: dict[str, Any] = {
        "series_id": manifest_row["series_id"],
        "sample_name": manifest_row["sample_name"],
        "sample_uid": manifest_row["sample_uid"],
        "flatfield_uid": manifest_row["flatfield_uid"],
        "h5_path": manifest_row["h5_path"],
        "flatfield_h5_path": manifest_row["flatfield_h5_path"],
        "sample_scan_time": manifest_row["sample_scan_time"],
        "frame_start": math.nan,
        "frame_stop_inclusive": math.nan,
        "frame_range": "",
        "n_frames_in_bin": math.nan,
        "time_axis_source": "",
        "timestamp_utc": "",
        "sequential_index": math.nan,
        "elapsed_time": math.nan,
        "elapsed_time_unit": "",
        "white_line_intensity": math.nan,
        "white_line_intensity_uncertainty": math.nan,
        "roi_signal": math.nan,
        "snr": math.nan,
        "qc_flags": manifest_row["qc_flags"],
        "qc_failed": False,
    }
    if use_energy:
        record.update(
            {
                "E0_eV": math.nan,
                "E0_uncertainty_eV": math.nan,
                "delta_E0_eV": math.nan,
            }
        )
    else:
        record.update(
            {
                "edge_position_pixel": math.nan,
                "edge_position_uncertainty_pixel": math.nan,
                "delta_edge_position_pixel": math.nan,
            }
        )
    return record


def _append_flag(record: dict[str, Any], flag: str) -> None:
    record["qc_flags"] = _join_flags([*_split_flags(record.get("qc_flags", "")), flag])


def _set_sequential_fallback(record: dict[str, Any], sequential_index: int) -> None:
    """Give failed records a visible, explicit ordinal time coordinate."""

    record["sequential_index"] = int(sequential_index)
    record["time_axis_source"] = "sequential_spectrum_index"
    record["elapsed_time"] = float(sequential_index)
    record["elapsed_time_unit"] = "sequential_index"


def _update_fatal_status(records: Iterable[dict[str, Any]]) -> None:
    for record in records:
        record["qc_failed"] = any(flag in FATAL_QC_FLAGS for flag in _split_flags(record.get("qc_flags", "")))


def _apply_roi_signal_drift(records: list[dict[str, Any]], config: Mapping[str, Any]) -> None:
    candidates = [float(row["roi_signal"]) for row in records if np.isfinite(row.get("roi_signal", math.nan))]
    n_ref = max(1, int(config["roi_signal_reference_bins"]))
    if not candidates:
        return
    baseline = float(np.median(candidates[:n_ref]))
    if not np.isfinite(baseline) or abs(baseline) <= np.finfo(float).eps:
        return
    threshold = float(config["roi_signal_drift_fraction"])
    for row in records:
        value = row.get("roi_signal", math.nan)
        if np.isfinite(value) and abs(float(value) - baseline) / abs(baseline) > threshold:
            _append_flag(row, "roi_signal_drift")


def _set_edge_deltas(records: list[dict[str, Any]], use_energy: bool) -> None:
    position_key = "E0_eV" if use_energy else "edge_position_pixel"
    delta_key = "delta_E0_eV" if use_energy else "delta_edge_position_pixel"
    baseline = next((float(row[position_key]) for row in records if np.isfinite(row.get(position_key, math.nan))), math.nan)
    if not np.isfinite(baseline):
        return
    for row in records:
        value = row.get(position_key, math.nan)
        if np.isfinite(value):
            row[delta_key] = float(value) - baseline


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _manifest_fields() -> list[str]:
    return [
        "series_id",
        "sample_name",
        "sample_uid",
        "sample_scan_id",
        "sample_idx",
        "sample_scan_time",
        "flatfield_uid",
        "flatfield_sample_name",
        "flatfield_scan_time",
        "h5_path",
        "h5_exists",
        "flatfield_h5_path",
        "flatfield_h5_exists",
        "qc_flags",
    ]


def _result_fields(use_energy: bool) -> list[str]:
    fields = [
        "series_id",
        "sample_name",
        "sample_uid",
        "flatfield_uid",
        "h5_path",
        "flatfield_h5_path",
        "sample_scan_time",
        "frame_start",
        "frame_stop_inclusive",
        "frame_range",
        "n_frames_in_bin",
        "time_axis_source",
        "timestamp_utc",
        "sequential_index",
        "elapsed_time",
        "elapsed_time_unit",
        "white_line_intensity",
        "white_line_intensity_uncertainty",
    ]
    if use_energy:
        fields += ["E0_eV", "E0_uncertainty_eV", "delta_E0_eV"]
    else:
        fields += [
            "edge_position_pixel",
            "edge_position_uncertainty_pixel",
            "delta_edge_position_pixel",
        ]
    fields += ["roi_signal", "snr", "qc_flags", "qc_failed"]
    fields += ["h5_read_error"]
    return fields


def _save_processed_spectra(
    path: Path,
    spectra: list[np.ndarray],
    smoothed: list[np.ndarray],
    records: Sequence[Mapping[str, Any]],
    energy_axis: np.ndarray | None,
    spectrum_result_indices: Sequence[int],
) -> None:
    if spectra:
        width = max(spec.size for spec in spectra)
        raw_out = np.full((len(records), width), np.nan, dtype=np.float32)
        smooth_out = np.full((len(records), width), np.nan, dtype=np.float32)
        for result_index, spec in zip(spectrum_result_indices, spectra):
            raw_out[int(result_index), : spec.size] = spec
        for result_index, spec in zip(spectrum_result_indices, smoothed):
            smooth_out[int(result_index), : spec.size] = spec
    else:
        raw_out = np.empty((0, 0), dtype=np.float32)
        smooth_out = np.empty((0, 0), dtype=np.float32)
        width = 0
    np.savez_compressed(
        path,
        normalized_spectra=raw_out,
        feature_smoothed_spectra=smooth_out,
        pixel_axis=np.arange(width, dtype=float),
        energy_axis=np.asarray(energy_axis, dtype=float) if energy_axis is not None else np.empty(0, dtype=float),
        sample_uid=np.asarray([row.get("sample_uid", "") for row in records], dtype="U36"),
        frame_start=np.asarray([row.get("frame_start", math.nan) for row in records], dtype=float),
        frame_stop_inclusive=np.asarray([row.get("frame_stop_inclusive", math.nan) for row in records], dtype=float),
        elapsed_time=np.asarray([row.get("elapsed_time", math.nan) for row in records], dtype=float),
        sequential_index=np.asarray([row.get("sequential_index", math.nan) for row in records], dtype=float),
        spectrum_result_index=np.asarray(spectrum_result_indices, dtype=int),
    )


def _plot_time_series(
    rows: Sequence[Mapping[str, Any]],
    value_key: str,
    uncertainty_key: str | None,
    ylabel: str,
    title: str,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Plot every unaveraged time point; missing/fatal-QC points stay visible."""

    finite_elapsed = [float(row["elapsed_time"]) for row in rows if np.isfinite(row.get("elapsed_time", math.nan))]
    timestamp_sources = {row.get("time_axis_source") for row in rows if row.get("time_axis_source")}
    use_elapsed = bool(finite_elapsed) and timestamp_sources == {"frame_timestamp"}
    x = np.asarray(
        [row.get("elapsed_time", math.nan) if use_elapsed else row.get("sequential_index", math.nan) for row in rows],
        dtype=float,
    )
    y = np.asarray([row.get(value_key, math.nan) for row in rows], dtype=float)
    failed = np.asarray([bool(row.get("qc_failed", False)) for row in rows], dtype=bool)
    warnings = np.asarray([bool(_split_flags(row.get("qc_flags", ""))) and not row.get("qc_failed", False) for row in rows], dtype=bool)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    good = np.isfinite(x) & np.isfinite(y) & ~failed & ~warnings
    warn = np.isfinite(x) & np.isfinite(y) & warnings
    bad = np.isfinite(x) & np.isfinite(y) & failed
    missing = np.isfinite(x) & ~np.isfinite(y)

    if np.any(good):
        ax.scatter(x[good], y[good], s=28, color="#1f77b4", marker="o", label="QC pass", zorder=3)
    if np.any(warn):
        ax.scatter(x[warn], y[warn], s=42, color="#d99000", marker="^", label="QC warning", zorder=3)
    if np.any(bad):
        ax.scatter(x[bad], y[bad], s=42, color="#c62828", marker="x", label="QC failed", zorder=4)
    if np.any(missing):
        ax.scatter(x[missing], np.zeros(np.count_nonzero(missing)), s=36, color="#c62828", marker="x", label="metric unavailable", zorder=4)

    if uncertainty_key:
        err = np.asarray([row.get(uncertainty_key, math.nan) for row in rows], dtype=float)
        with_errors = (good | warn) & np.isfinite(err) & (err >= 0)
        if np.any(with_errors):
            ax.errorbar(x[with_errors], y[with_errors], yerr=err[with_errors], fmt="none", ecolor="#5b6770", capsize=2, alpha=0.75, zorder=2)

    ax.set_title(title)
    ax.set_xlabel("elapsed time (s)" if use_elapsed else "sequential spectrum index")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.22)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", frameon=False)
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)


def _write_qc_report(
    path: Path,
    series_id: str,
    manifest: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    calibration_info: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    counts: Counter[str] = Counter()
    for row in manifest:
        counts.update(_split_flags(row.get("qc_flags", "")))
    for row in results:
        counts.update(_split_flags(row.get("qc_flags", "")))
    all_flags = [
        "missing_h5",
        "missing_flatfield",
        "low_snr",
        "normalization_failed",
        "white_line_fit_failed",
        "edge_fit_failed",
        "multiple_derivative_peaks",
        "roi_signal_drift",
        "energy_calibration_missing",
    ]
    lines = [
        f"# {series_id} XANES time-series QC report",
        "",
        f"- Matching scan-table UIDs: {len(manifest)}",
        f"- Retained time bins: {len(results)}",
        f"- Frame bin size: {config['frame_bin_size']}",
        f"- Energy calibration available: {bool(calibration_info.get('available', False))}",
        f"- Calibration source: {calibration_info.get('source', 'not available')}",
        "",
        "## QC flag counts",
        "",
        "| Flag | Count |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {flag} | {counts.get(flag, 0)} |" for flag in all_flags)
    if not manifest:
        lines.extend(
            [
                "",
                "## Input availability",
                "",
                "No scan-table entries matched this series selector. No experimental spectrum was invented or substituted.",
            ]
        )
    lines.extend(
        [
            "",
            "## Method provenance",
            "",
            "Image extraction uses the preview workflow's flatfield average, spatial median filter, image-space AVER_N binning, log(flat/sample), tilted-band ROI weighting, and fixed edge-step normalisation windows. White-line and derivative fits use one fixed configuration for the entire series.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_series(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run manifest creation, feature extraction, QC, and all requested exports."""

    cfg = validate_config(config)
    output_dir = Path(cfg["output_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    series_id = str(cfg["series_id"])
    manifest = build_series_manifest(cfg)

    manifest_path = output_dir / f"{series_id}_series_manifest.csv"
    _write_csv(manifest_path, manifest, _manifest_fields())

    initial_axis, calibration_info = _make_energy_axis(cfg, width=516)
    use_energy = initial_axis is not None
    if not use_energy:
        calibration_info = {"available": False, "reason": "energy_calibration_missing"}

    results: list[dict[str, Any]] = []
    spectra: list[np.ndarray] = []
    smoothed_spectra: list[np.ndarray] = []
    spectrum_result_indices: list[int] = []
    energy_axis: np.ndarray | None = initial_axis
    flat_cache: dict[str, tuple[np.ndarray, tuple[int, int], np.ndarray, np.ndarray]] = {}
    first_timestamp: float | None = None
    sequential_index = 0

    try:
        roi = load_roi_json(cfg["roi_json_path"])
    except Exception:  # noqa: BLE001
        roi = None
        roi_failed = True
    else:
        roi_failed = False

    for manifest_row in manifest:
        record = _record_template(manifest_row, use_energy=use_energy)
        if not use_energy:
            _append_flag(record, "energy_calibration_missing")
        if roi_failed:
            _append_flag(record, "roi_load_failed")
            _set_sequential_fallback(record, sequential_index)
            results.append(record)
            sequential_index += 1
            continue
        if not manifest_row["h5_exists"] or not manifest_row["flatfield_h5_exists"]:
            _set_sequential_fallback(record, sequential_index)
            results.append(record)
            sequential_index += 1
            continue

        try:
            with h5py.File(manifest_row["h5_path"], "r") as sample_h5:
                dataset = sample_h5[cfg["h5_dataset_path"].lstrip("/")]
                if dataset.ndim != 3:
                    raise ValueError("sample data must have shape (frames, rows, columns)")
                n_frames, height, width = (int(value) for value in dataset.shape)
                timestamps, timestamp_source = load_frame_timestamps(sample_h5, n_frames)

                if energy_axis is None or len(energy_axis) != width:
                    candidate_axis, candidate_info = _make_energy_axis(cfg, width=width)
                    if candidate_axis is None:
                        use_energy = False
                        energy_axis = None
                        calibration_info = candidate_info
                    else:
                        use_energy = True
                        energy_axis = candidate_axis
                        calibration_info = candidate_info

                flat_path = str(manifest_row["flatfield_h5_path"])
                if flat_path not in flat_cache:
                    roi_spec, (row_start, row_stop), row_weights, col_weight_sum = prepare_preview_roi_weights(
                        (height, width),
                        roi=roi,
                        dtype=np.float32,
                    )
                    del roi_spec
                    with h5py.File(flat_path, "r") as flat_h5:
                        flat_dataset = flat_h5[cfg["h5_dataset_path"].lstrip("/")]
                        if flat_dataset.ndim != 3 or tuple(flat_dataset.shape[1:]) != (height, width):
                            raise ValueError("flatfield detector shape does not match sample detector shape")
                        flat_average = np.average(
                            np.asarray(
                                flat_dataset[:, row_start:row_stop, :],
                                dtype=np.float32,
                            ),
                            axis=0,
                        )
                    flat_cache[flat_path] = (flat_average, (row_start, row_stop), row_weights, col_weight_sum)

                flat_average, (row_start, row_stop), row_weights, col_weight_sum = flat_cache[flat_path]
                bin_size = int(cfg["frame_bin_size"])
                starts = list(range(0, n_frames, bin_size))
                if not bool(cfg.get("include_incomplete_final_bin", True)) and starts and starts[-1] + bin_size > n_frames:
                    starts = starts[:-1]

                for frame_start in starts:
                    frame_stop = min(frame_start + bin_size, n_frames)
                    filtered_frames = np.asarray(dataset[frame_start:frame_stop, row_start:row_stop, :], dtype=np.float32)
                    if int(cfg["median_size"]) > 1:
                        filtered_frames = median_filter(
                            filtered_frames,
                            size=(1, int(cfg["median_size"]), int(cfg["median_size"])),
                            mode="nearest",
                        )
                    normalised, raw_spectrum, _norm_info = _extract_normalised_spectrum(
                        filtered_frames,
                        flat_average,
                        row_weights,
                        col_weight_sum,
                        cfg["normalization"],
                    )
                    point = _record_template(manifest_row, use_energy=use_energy)
                    if not use_energy:
                        _append_flag(point, "energy_calibration_missing")
                    point.update(
                        {
                            "frame_start": frame_start,
                            "frame_stop_inclusive": frame_stop - 1,
                            "frame_range": f"{frame_start}-{frame_stop - 1}",
                            "n_frames_in_bin": frame_stop - frame_start,
                            "sequential_index": sequential_index,
                            "roi_signal": float(
                                (filtered_frames.mean(axis=0) * row_weights).sum() / np.sum(row_weights)
                            ),
                            "snr": _estimate_snr(raw_spectrum, cfg["normalization"]),
                        }
                    )
                    if timestamps is not None:
                        bin_timestamp = float(np.mean(timestamps[frame_start:frame_stop]))
                        first_timestamp = bin_timestamp if first_timestamp is None else first_timestamp
                        point["time_axis_source"] = "frame_timestamp"
                        point["timestamp_utc"] = _safe_timestamp_iso(bin_timestamp)
                        point["elapsed_time"] = bin_timestamp - first_timestamp
                        point["elapsed_time_unit"] = "s"
                    else:
                        point["time_axis_source"] = "sequential_spectrum_index"
                        point["elapsed_time"] = float(sequential_index)
                        point["elapsed_time_unit"] = "sequential_index"

                    if normalised is None:
                        _append_flag(point, "normalization_failed")
                        spectrum_result_indices.append(len(results))
                        spectra.append(np.full(width, np.nan, dtype=float))
                        smoothed_spectra.append(np.full(width, np.nan, dtype=float))
                        results.append(point)
                        sequential_index += 1
                        continue

                    measurement = measure_xanes_features(normalised, cfg, energy_axis=energy_axis if use_energy else None)
                    for flag in measurement["flags"]:
                        _append_flag(point, flag)
                    if np.isfinite(point["snr"]) and point["snr"] < float(cfg["minimum_snr"]):
                        _append_flag(point, "low_snr")
                    white_unc, edge_unc = _bootstrap_features(
                        filtered_frames,
                        flat_average,
                        row_weights,
                        col_weight_sum,
                        cfg,
                        energy_axis if use_energy else None,
                        seed=int(cfg["random_seed"]) + sequential_index + int(
                            hashlib.sha256(manifest_row["sample_uid"].encode("ascii")).hexdigest()[:8], 16
                        ),
                    )
                    point["white_line_intensity"] = measurement["white_line_intensity"]
                    point["white_line_intensity_uncertainty"] = white_unc
                    if use_energy:
                        point["E0_eV"] = measurement["edge_position"]
                        point["E0_uncertainty_eV"] = edge_unc
                    else:
                        point["edge_position_pixel"] = measurement["edge_position"]
                        point["edge_position_uncertainty_pixel"] = edge_unc
                    spectrum_result_indices.append(len(results))
                    spectra.append(np.asarray(normalised, dtype=float))
                    smoothed_spectra.append(np.asarray(measurement["smoothed_spectrum"], dtype=float))
                    results.append(point)
                    sequential_index += 1
        except Exception as exc:  # noqa: BLE001
            _append_flag(record, "h5_read_failed")
            record["h5_read_error"] = f"{type(exc).__name__}: {exc}"
            _set_sequential_fallback(record, sequential_index)
            results.append(record)
            sequential_index += 1

    _apply_roi_signal_drift(results, cfg)
    _set_edge_deltas(results, use_energy=use_energy)
    _update_fatal_status(results)

    # A first HDF5 with an invalid calibration can switch the output to pixel
    # mode.  Normalise all records to the final, scientifically valid unit.
    if not use_energy:
        for record in results:
            if "E0_eV" in record:
                record["edge_position_pixel"] = math.nan
                record["edge_position_uncertainty_pixel"] = math.nan
                record["delta_edge_position_pixel"] = math.nan
                for key in ("E0_eV", "E0_uncertainty_eV", "delta_E0_eV"):
                    record.pop(key, None)
                _append_flag(record, "energy_calibration_missing")

    result_path = output_dir / f"{series_id}_XANES_time_series_results.csv"
    _write_csv(result_path, results, _result_fields(use_energy=use_energy))
    spectra_path = output_dir / f"{series_id}_processed_spectra.npz"
    _save_processed_spectra(
        spectra_path,
        spectra,
        smoothed_spectra,
        results,
        energy_axis if use_energy else None,
        spectrum_result_indices,
    )

    resolved_config = dict(cfg)
    resolved_config["algorithm_provenance"] = {
        "preview_notebook": "run_preview_20260420.ipynb",
        "shared_roi": "saved tilted-band ROI; interactive editor disabled in batch mode",
        "extraction": "flat average -> spatial median -> image-space frame bin -> log(flat/sample) -> roi_weighted_column_mean equivalent",
        "normalization": "fixed edge-step windows matching preview settings",
        "edge_definition": "maximum first derivative with local quadratic refinement",
        "alignment": "none; spectra are not cross-aligned before measuring edge shifts",
    }
    resolved_config["calibration_status"] = calibration_info
    config_path = output_dir / f"{series_id}_analysis_config.json"
    config_path.write_text(json.dumps(resolved_config, indent=2, cls=_NumpyJSONEncoder) + "\n", encoding="utf-8")

    white_png = output_dir / f"{series_id}_white_line_vs_time.png"
    white_pdf = output_dir / f"{series_id}_white_line_vs_time.pdf"
    _plot_time_series(
        results,
        "white_line_intensity",
        "white_line_intensity_uncertainty",
        "normalised white-line intensity",
        f"{series_id}: Pt white-line intensity",
        white_png,
        white_pdf,
    )
    if use_energy:
        edge_prefix = f"{series_id}_edge_position_vs_time"
        delta_prefix = f"{series_id}_delta_edge_position_vs_time"
        edge_key, edge_unc, delta_key = "E0_eV", "E0_uncertainty_eV", "delta_E0_eV"
        edge_label, delta_label = "E0 (eV)", "ΔE0 (eV)"
    else:
        edge_prefix = f"{series_id}_edge_position_pixel_vs_time"
        delta_prefix = f"{series_id}_delta_edge_position_pixel_vs_time"
        edge_key, edge_unc, delta_key = (
            "edge_position_pixel",
            "edge_position_uncertainty_pixel",
            "delta_edge_position_pixel",
        )
        edge_label, delta_label = "edge position (pixel)", "Δ edge position (pixel)"
    edge_png = output_dir / f"{edge_prefix}.png"
    edge_pdf = output_dir / f"{edge_prefix}.pdf"
    delta_png = output_dir / f"{delta_prefix}.png"
    delta_pdf = output_dir / f"{delta_prefix}.pdf"
    _plot_time_series(results, edge_key, edge_unc, edge_label, f"{series_id}: Pt edge position", edge_png, edge_pdf)
    # Delta values share a common baseline spectrum.  A statistically sound
    # uncertainty needs the baseline covariance; do not reuse the absolute
    # edge uncertainty as if it described that covariance.
    _plot_time_series(results, delta_key, None, delta_label, f"{series_id}: Δ edge position", delta_png, delta_pdf)

    qc_path = output_dir / f"{series_id}_QC_report.md"
    _write_qc_report(qc_path, series_id, manifest, results, calibration_info, cfg)
    return {
        "manifest": str(manifest_path),
        "results": str(result_path),
        "spectra": str(spectra_path),
        "config": str(config_path),
        "qc_report": str(qc_path),
        "plots": [str(white_png), str(white_pdf), str(edge_png), str(edge_pdf), str(delta_png), str(delta_pdf)],
        "n_manifest_rows": len(manifest),
        "n_timepoints": len(results),
        "energy_calibration_available": bool(use_energy),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON analysis configuration")
    parser.add_argument("--write-default-config", type=Path, help="write a documented configuration template and exit")
    args = parser.parse_args(argv)
    if args.write_default_config:
        args.write_default_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_default_config.write_text(json.dumps(default_config(), indent=2) + "\n", encoding="utf-8")
        return 0
    if args.config is None:
        parser.error("--config is required unless --write-default-config is used")
    outputs = analyze_series(load_config(args.config))
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - command-line entry point
    raise SystemExit(main())
