"""Interactive HTML reports for two-dimensional dispersive-XAS mappings.

The numerical mapping workflow deliberately lives outside this module.  This
module accepts already-computed maps (and, optionally, a spectrum at every map
pixel) and writes a portable, browser-readable Plotly report.

Plotly is an optional dependency and is imported only when a report is
written.  By default the generated page pins the Plotly.js CDN URL to the
Plotly.js version bundled with the installed ``plotly`` Python package.  A
caller may provide ``plotly_cdn=...`` to use an explicitly managed URL.
"""

from __future__ import annotations

import base64
import html
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
from urllib.parse import quote, urlsplit

import numpy as np

__all__ = ["write_mapping_report", "write_mapping_index"]


_DEFAULT_LABELS = {
    "title": "2D XAS Mapping Report",
    "x": "X",
    "y": "Y",
    "edge_jump": "Absorption edge jump",
    "edge_shift": "Absorption edge shift",
    "edge_position": "Absorption edge position",
    "derivative_peak": "Derivative peak",
    "frame_index": "Frame index",
    "spectral_axis": "Detector column",
    "spectrum": "μ spectrum",
    "derivative": "dμ/d(detector column)",
}

_DEFAULT_UNITS = {
    "x": "",
    "y": "",
    "edge_jump": "a.u.",
    "edge_shift": "detector pixel",
    "edge_position": "detector pixel",
    "derivative_peak": "a.u./detector pixel",
    "frame_index": "",
    "spectral_axis": "detector pixel",
    "spectrum": "a.u.",
    "derivative": "a.u./detector pixel",
}


def _normalise_text_mapping(
    values: Mapping[str, Any] | None,
    defaults: Mapping[str, str],
    name: str,
) -> dict[str, str]:
    if values is not None and not isinstance(values, Mapping):
        raise TypeError(f"{name} must be a mapping or None.")
    out = dict(defaults)
    if values:
        out.update({str(key): str(value) for key, value in values.items()})
    return out


def _normalise_json_value(value: Any) -> Any:
    """Convert common scientific/Python values to JSON-compatible values."""
    if isinstance(value, np.generic):
        return _normalise_json_value(value.item())
    if isinstance(value, np.ndarray):
        return [_normalise_json_value(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _normalise_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalise_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping or None.")
    return {str(key): _normalise_json_value(value) for key, value in metadata.items()}


def _as_axis(values: Any, name: str) -> np.ndarray:
    try:
        axis = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a one-dimensional numeric axis.") from exc
    if axis.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {axis.shape}.")
    if axis.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must contain only finite values.")
    return axis


def _as_map(values: Any, name: str, shape: tuple[int, int]) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric two-dimensional array.") from exc
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {array.shape}.")
    return array


def _as_snapshot(values: Any, name: str) -> np.ndarray:
    """Return one non-empty, real-valued detector image."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric two-dimensional array.") from exc
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise TypeError(f"{name} must be a real numeric two-dimensional array.")
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(
            f"{name} must be a non-empty two-dimensional array; got shape {array.shape}."
        )
    return np.asarray(array, dtype=np.float64)


def _snapshot_frame(value: Any, name: str, default: int) -> int:
    if value is None:
        return int(default)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a non-negative integer.")
    try:
        frame = int(value)
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a non-negative integer.") from exc
    if not math.isfinite(numeric) or numeric != frame or frame < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return frame


def _normalise_snapshot_roi(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Return validated tilted-band geometry for detector snapshot overlays."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("snapshot_roi must be a mapping or None.")
    required = ("center_row_at_col0", "slope_per_col", "half_width")
    missing = [name for name in required if name not in value]
    if missing:
        raise ValueError("snapshot_roi is missing required fields: " + ", ".join(missing))
    geometry: dict[str, float] = {}
    for name in required:
        try:
            number = float(value[name])
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"snapshot_roi.{name} must be a finite number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"snapshot_roi.{name} must be a finite number.")
        geometry[name] = number
    if geometry["half_width"] <= 0:
        raise ValueError("snapshot_roi.half_width must be greater than zero.")
    return {
        **geometry,
        "label": str(value.get("label", "Saved detector ROI")),
    }


def _pack_float32(array: np.ndarray) -> dict[str, Any]:
    """Pack an array as explicitly little-endian, contiguous float32 bytes."""
    little = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
    return {
        "encoding": "base64",
        "dtype": "<f4",
        "shape": [int(value) for value in little.shape],
        "data": base64.b64encode(little.tobytes(order="C")).decode("ascii"),
    }


def _pack_uint8(array: np.ndarray) -> dict[str, Any]:
    packed = np.ascontiguousarray(np.asarray(array, dtype=np.uint8))
    return {
        "encoding": "base64",
        "dtype": "|u1",
        "shape": [int(value) for value in packed.shape],
        "data": base64.b64encode(packed.tobytes(order="C")).decode("ascii"),
    }


def _json_for_script(value: Any) -> str:
    """Serialize JSON without allowing user text to terminate a script tag."""
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        encoded.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _axis_title(label: str, unit: str) -> str:
    return f"{label} ({unit})" if unit else label


def _finite_range(
    array: np.ndarray,
    valid: np.ndarray,
    *,
    symmetric_abs: bool = False,
) -> list[float]:
    values = np.asarray(array, dtype=np.float64)[valid & np.isfinite(array)]
    if values.size == 0:
        return [0.0, 1.0]
    if symmetric_abs:
        bound = float(np.percentile(np.abs(values), 98.0))
        low, high = -bound, bound
    else:
        low, high = (float(value) for value in np.percentile(values, [2.0, 98.0]))
    if high <= low:
        pad = max(abs(low) * 0.05, 0.5)
        low -= pad
        high += pad
    return [low, high]


def _snapshot_range(array: np.ndarray) -> list[float]:
    """Match the Chen preview's independent 1st/99th percentile image scale."""
    finite = np.asarray(array, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [0.0, 1.0]
    low, high = (float(value) for value in np.percentile(finite, [1.0, 99.0]))
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return [low, high]


def _diagnostic_image_range(array: np.ndarray) -> list[float]:
    """Return the Xia-style 1st/99.5th percentile detector-image scale."""
    finite = np.asarray(array, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [0.0, 1.0]
    low, high = (float(value) for value in np.percentile(finite, [1.0, 99.5]))
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return [low, high]


def _normalise_calibration_diagnostic(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("calibration_diagnostic must be a mapping or None.")
    required = (
        "experimental_energy_eV",
        "experimental_normalized",
        "reference_energy_eV",
        "reference_normalized",
        "declared_e0_eV",
    )
    missing = [name for name in required if name not in value]
    if missing:
        raise ValueError(
            "calibration_diagnostic is missing required fields: " + ", ".join(missing)
        )
    experimental_energy = _as_axis(
        value["experimental_energy_eV"], "calibration_diagnostic.experimental_energy_eV"
    )
    experimental_normalized = _as_axis(
        value["experimental_normalized"], "calibration_diagnostic.experimental_normalized"
    )
    reference_energy = _as_axis(
        value["reference_energy_eV"], "calibration_diagnostic.reference_energy_eV"
    )
    reference_normalized = _as_axis(
        value["reference_normalized"], "calibration_diagnostic.reference_normalized"
    )
    if experimental_energy.size != experimental_normalized.size:
        raise ValueError(
            "calibration_diagnostic experimental energy/spectrum lengths must match."
        )
    if reference_energy.size != reference_normalized.size:
        raise ValueError(
            "calibration_diagnostic reference energy/spectrum lengths must match."
        )
    if not np.all(np.diff(experimental_energy) > 0):
        raise ValueError("calibration_diagnostic experimental energy must increase.")
    if not np.all(np.diff(reference_energy) > 0):
        raise ValueError("calibration_diagnostic reference energy must increase.")
    declared_e0 = float(value["declared_e0_eV"])
    if not math.isfinite(declared_e0):
        raise ValueError("calibration_diagnostic.declared_e0_eV must be finite.")
    return {
        "experimental_energy_eV": [float(item) for item in experimental_energy],
        "experimental_normalized": [float(item) for item in experimental_normalized],
        "reference_energy_eV": [float(item) for item in reference_energy],
        "reference_normalized": [float(item) for item in reference_normalized],
        "declared_e0_eV": declared_e0,
        "experimental_label": str(value.get("experimental_label", "Experimental foil")),
        "reference_label": str(value.get("reference_label", "Reference foil")),
        "metadata": _normalise_metadata(value.get("metadata")),
    }


def _normalise_roi_diagnostic(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("roi_diagnostic must be a mapping or None.")
    required = (
        "foil_flat_image",
        "mapping_flat_image",
        "detector_columns",
        "applied_top_rows",
        "applied_bottom_rows",
        "mapping_fit_top_rows",
        "mapping_fit_bottom_rows",
        "foil_spectrum_pixels",
        "foil_spectrum_mu",
    )
    missing = [name for name in required if name not in value]
    if missing:
        raise ValueError("roi_diagnostic is missing required fields: " + ", ".join(missing))
    foil_flat = _as_snapshot(value["foil_flat_image"], "roi_diagnostic.foil_flat_image")
    mapping_flat = _as_snapshot(
        value["mapping_flat_image"], "roi_diagnostic.mapping_flat_image"
    )
    if mapping_flat.shape != foil_flat.shape:
        raise ValueError("roi_diagnostic foil and mapping flat images must have the same shape.")
    columns = _as_axis(value["detector_columns"], "roi_diagnostic.detector_columns")
    if columns.size != foil_flat.shape[1]:
        raise ValueError(
            "roi_diagnostic.detector_columns must match the detector-image width."
        )
    line_fields = (
        "applied_top_rows",
        "applied_bottom_rows",
        "mapping_fit_top_rows",
        "mapping_fit_bottom_rows",
    )
    lines: dict[str, list[float]] = {}
    for name in line_fields:
        axis = _as_axis(value[name], f"roi_diagnostic.{name}")
        if axis.size != columns.size:
            raise ValueError(f"roi_diagnostic.{name} must match detector_columns length.")
        lines[name] = [float(item) for item in axis]
    spectrum_pixels = _as_axis(
        value["foil_spectrum_pixels"], "roi_diagnostic.foil_spectrum_pixels"
    )
    spectrum_mu = _as_axis(value["foil_spectrum_mu"], "roi_diagnostic.foil_spectrum_mu")
    if spectrum_pixels.size != spectrum_mu.size:
        raise ValueError("roi_diagnostic foil spectrum pixel/mu lengths must match.")
    return {
        "shape": [int(foil_flat.shape[0]), int(foil_flat.shape[1])],
        "foil_flat_image": _pack_float32(foil_flat),
        "mapping_flat_image": _pack_float32(mapping_flat),
        "ranges": {
            "foil_flat": _diagnostic_image_range(foil_flat),
            "mapping_flat": _diagnostic_image_range(mapping_flat),
        },
        "detector_columns": [float(item) for item in columns],
        **lines,
        "foil_spectrum_pixels": [float(item) for item in spectrum_pixels],
        "foil_spectrum_mu": [float(item) for item in spectrum_mu],
        "foil_flat_label": str(value.get("foil_flat_label", "Foil flat")),
        "mapping_flat_label": str(value.get("mapping_flat_label", "Mapping flat")),
        "foil_label": str(value.get("foil_label", "Foil")),
        "image_value_label": str(
            value.get("image_value_label", "Displayed detector intensity")
        ),
        "image_value_unit": str(value.get("image_value_unit", "")),
        "metadata": _normalise_metadata(value.get("metadata")),
    }


def _initial_valid_point(valid: np.ndarray) -> list[int] | None:
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return None
    centre_row = (valid.shape[0] - 1) / 2.0
    centre_col = (valid.shape[1] - 1) / 2.0
    distance = (rows - centre_row) ** 2 + (cols - centre_col) ** 2
    selected = int(np.argmin(distance))
    return [int(rows[selected]), int(cols[selected])]


def _resolve_plotly_cdn(plotly_cdn: str | None) -> str:
    if plotly_cdn is not None:
        value = str(plotly_cdn).strip()
        if not value:
            raise ValueError("plotly_cdn must not be empty.")
        return value
    try:
        from plotly.offline import get_plotlyjs_version
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise ImportError(
            "Writing a mapping report requires the optional 'plotly' package "
            "to determine a pinned Plotly.js CDN version. Install the "
            "'notebook' extra or pass plotly_cdn explicitly."
        ) from exc
    version = str(get_plotlyjs_version()).strip()
    if not version:
        raise RuntimeError("The installed plotly package did not report a Plotly.js version.")
    return f"https://cdn.plot.ly/plotly-{version}.min.js"


def _metadata_section(metadata: Mapping[str, Any]) -> str:
    if not metadata:
        return ""
    rows: list[str] = []
    for key, value in metadata.items():
        rendered = json.dumps(value, ensure_ascii=False, sort_keys=True) if not isinstance(value, str) else value
        rows.append(
            "<div class=\"metadata-row\">"
            f"<dt>{html.escape(str(key))}</dt>"
            f"<dd>{html.escape(str(rendered))}</dd>"
            "</div>"
        )
    return (
        '<details id="mapping-metadata" class="metadata"><summary>Report metadata</summary>'
        f'<dl>{"".join(rows)}</dl></details>'
    )


def _atomic_write_text(destination: Path, page: str) -> None:
    """Write a complete HTML page before atomically replacing its destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(page)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


_REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>__DOCUMENT_TITLE__</title>
  <script src="__PLOTLY_CDN__"></script>
  <style>
    :root {
      color-scheme: light;
      --ink: #172033;
      --muted: #5f6b7a;
      --line: #d7dde6;
      --surface: #f7f9fc;
      --focus: #1769aa;
    }
    * { box-sizing: border-box; }
    body { margin: 0; color: var(--ink); background: #fff; font-family: Arial, sans-serif; }
    #mapping-report { width: min(1500px, 100%); margin: 0 auto; padding: 16px 18px 28px; }
    header { margin: 0 0 4px; }
    h1 { margin: 0; font-size: clamp(21px, 2.4vw, 30px); line-height: 1.25; }
    .subtitle { margin: 5px 0 0; color: var(--muted); font-size: 13px; }
    #mapping-report-plot { width: 100%; min-height: 760px; }
    #selected-point-info {
      display: flex; flex-wrap: wrap; gap: 7px 18px; align-items: center;
      min-height: 44px; margin: 4px 0 12px; padding: 10px 12px;
      border: 1px solid var(--line); border-radius: 8px; background: var(--surface);
      font-size: 13px; font-variant-numeric: tabular-nums;
    }
    .selection-heading { font-weight: 700; }
    .selection-item { white-space: nowrap; }
    #mapping-controls {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 10px; margin-top: 8px;
    }
    .control-card { border: 1px solid var(--line); border-radius: 8px; padding: 11px; background: var(--surface); }
    .control-card h2 { margin: 0 0 8px; font-size: 14px; }
    .control-row { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
    label { color: #3f4b5b; font-size: 12px; }
    input { width: 105px; padding: 5px 7px; border: 1px solid #aeb8c5; border-radius: 4px; font-size: 12px; }
    button {
      padding: 6px 10px; border: 1px solid #9aa7b5; border-radius: 5px;
      color: var(--ink); background: white; font-size: 12px; cursor: pointer;
    }
    button:hover:not(:disabled) { border-color: var(--focus); color: var(--focus); }
    button:focus-visible, input:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
    button:disabled { cursor: not-allowed; color: #8c96a3; background: #edf0f4; }
    button[aria-pressed="true"] { border-color: var(--focus); color: #fff; background: var(--focus); }
    button[aria-pressed="true"]:hover { color: #fff; }
    .hint { margin: 7px 0 0; color: var(--muted); font-size: 11px; line-height: 1.4; }
    .metadata { margin-top: 12px; border-top: 1px solid var(--line); padding-top: 10px; font-size: 12px; }
    .metadata summary { cursor: pointer; font-weight: 700; }
    .metadata dl { margin: 9px 0 0; }
    .metadata-row { display: grid; grid-template-columns: minmax(130px, 220px) 1fr; gap: 10px; padding: 4px 0; }
    .metadata dt { color: var(--muted); }
    .metadata dd { margin: 0; overflow-wrap: anywhere; }
    .diagnostic-section {
      margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--line);
    }
    .diagnostic-section[hidden] { display: none; }
    .diagnostic-section h2 { margin: 0; font-size: clamp(18px, 2vw, 23px); }
    .diagnostic-subtitle {
      margin: 5px 0 9px; color: var(--muted); font-size: 12px; line-height: 1.45;
    }
    #calibration-diagnostic-plot { width: 100%; min-height: 500px; }
    .diagnostic-scroll { width: 100%; overflow-x: auto; }
    #roi-diagnostic-plot { width: 100%; min-width: 960px; min-height: 790px; }
    .diagnostic-summary {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 8px; margin-top: 6px;
    }
    .diagnostic-summary div {
      min-width: 0; padding: 8px 10px; border: 1px solid var(--line);
      border-radius: 6px; background: var(--surface); font-size: 11px;
      line-height: 1.45; overflow-wrap: anywhere;
    }
    .diagnostic-summary .warning { border-color: #d97706; background: #fff8ed; }
    #detector-snapshot-section {
      margin-top: 18px; padding-top: 14px; border-top: 1px solid var(--line);
    }
    #detector-snapshot-section[hidden] { display: none; }
    #detector-snapshot-section h2 { margin: 0; font-size: clamp(18px, 2vw, 23px); }
    .snapshot-subtitle { margin: 5px 0 8px; color: var(--muted); font-size: 12px; line-height: 1.45; }
    .snapshot-scroll { width: 100%; overflow-x: auto; }
    #detector-snapshot-plot { width: 100%; min-width: 1040px; min-height: 575px; }
    .snapshot-provenance {
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px;
      margin-top: 4px; color: var(--muted); font-size: 11px; line-height: 1.4;
    }
    .snapshot-provenance div {
      min-width: 0; padding: 7px 9px; border: 1px solid var(--line);
      border-radius: 6px; background: var(--surface); overflow-wrap: anywhere;
    }
    @media (max-width: 700px) {
      #mapping-report { padding: 12px 10px 22px; }
      #mapping-report-plot { min-height: 880px; }
      .metadata-row { grid-template-columns: 1fr; gap: 2px; }
      .snapshot-provenance { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main id="mapping-report" data-report-kind="dxas-2d-mapping">
    <header>
      <h1>__VISIBLE_TITLE__</h1>
      <p class="subtitle">Click either map to inspect one supplied μ spectrum and derivative, or use Compare pixels to overlay multiple supplied μ spectra. Use Plotly's modebar or drag to zoom and pan.</p>
    </header>
    <div id="mapping-report-plot" role="img" aria-label="Two linked XAS mapping heatmaps with selected or compared spectra"></div>
    <section id="selected-point-info" aria-live="polite" data-testid="selected-point-info"></section>
    <section id="mapping-controls" aria-label="Mapping display controls">
      <div class="control-card" data-map-control="edge_jump">
        <h2>__EDGE_JUMP_CONTROL_TITLE__ color range</h2>
        <div class="control-row">
          <label for="edge-jump-vmin">Vmin</label><input id="edge-jump-vmin" type="number" step="any"/>
          <label for="edge-jump-vmax">Vmax</label><input id="edge-jump-vmax" type="number" step="any"/>
          <button id="apply-edge-jump-range" type="button">Apply</button>
          <button id="reset-edge-jump-range" type="button">Reset</button>
        </div>
      </div>
      <div class="control-card" data-map-control="edge_shift">
        <h2>__EDGE_SHIFT_CONTROL_TITLE__ color range</h2>
        <div class="control-row">
          <label for="edge-shift-vmin">Vmin</label><input id="edge-shift-vmin" type="number" step="any"/>
          <label for="edge-shift-vmax">Vmax</label><input id="edge-shift-vmax" type="number" step="any"/>
          <button id="apply-edge-shift-range" type="button">Apply</button>
          <button id="reset-edge-shift-range" type="button">Reset</button>
        </div>
      </div>
      <div class="control-card">
        <h2>Spectrum tools</h2>
        <div class="control-row">
          <button id="download-selected-spectrum" data-testid="download-selected-spectrum" type="button">Download selected spectrum CSV</button>
          <button id="compare-pixels" data-testid="compare-pixels" type="button" aria-pressed="false">Compare pixels</button>
          <button id="clear-compared-pixels" data-testid="clear-compared-pixels" type="button" disabled>Clear comparison</button>
        </div>
        <p id="compare-pixels-status" class="hint" aria-live="polite">Compare mode is off. CSV exports the currently selected pixel.</p>
      </div>
    </section>
    __METADATA_SECTION__
    <section id="calibration-diagnostic-section" class="diagnostic-section" aria-labelledby="calibration-diagnostic-heading" hidden>
      <h2 id="calibration-diagnostic-heading">Foil Energy Calibration Diagnostic</h2>
      <p class="diagnostic-subtitle">Interactive overlay of the calibrated experimental foil and the local reference. Hover and zoom for exact energy/absorption values; QC and provenance remain visible below.</p>
      <div id="calibration-diagnostic-plot" role="img" aria-label="Experimental and reference foil calibration overlay"></div>
      <div id="calibration-diagnostic-summary" class="diagnostic-summary" aria-label="Calibration quality summary"></div>
    </section>
    <section id="roi-diagnostic-section" class="diagnostic-section" aria-labelledby="roi-diagnostic-heading" hidden>
      <h2 id="roi-diagnostic-heading">Detector ROI Transfer Diagnostic</h2>
      <p class="diagnostic-subtitle">Foil and mapping flatfields with the saved ROI overlay, an independent mapping-flat fit, and the integrated foil spectrum before energy calibration.</p>
      <div class="diagnostic-scroll">
        <div id="roi-diagnostic-plot" role="img" aria-label="Foil and mapping flatfields with detector ROI overlays and foil spectrum"></div>
      </div>
      <div id="roi-diagnostic-summary" class="diagnostic-summary" aria-label="Detector ROI quality summary"></div>
    </section>
    <section id="detector-snapshot-section" aria-labelledby="detector-snapshot-heading" hidden>
      <h2 id="detector-snapshot-heading">Raw Detector Snapshots</h2>
      <p class="snapshot-subtitle">Fixed diagnostic frames; hover, zoom, pan, or use the Plotly modebar to inspect detector pixels.</p>
      <div class="snapshot-scroll">
        <div id="detector-snapshot-plot" role="img" aria-label="Data, flat, and mux detector heatmaps"></div>
      </div>
      <div class="snapshot-provenance" aria-label="Detector snapshot provenance">
        <div id="detector-snapshot-data-source"></div>
        <div id="detector-snapshot-flat-source"></div>
        <div id="detector-snapshot-mux-source"></div>
      </div>
    </section>
  </main>
  <script id="mapping-report-payload" type="application/json">__PAYLOAD_JSON__</script>
  <script>
  (() => {
    "use strict";
    const payload = JSON.parse(document.getElementById("mapping-report-payload").textContent);
    const gd = document.getElementById("mapping-report-plot");
    const info = document.getElementById("selected-point-info");
    const csvButton = document.getElementById("download-selected-spectrum");
    const compareButton = document.getElementById("compare-pixels");
    const clearComparisonButton = document.getElementById("clear-compared-pixels");
    const compareStatus = document.getElementById("compare-pixels-status");
    const nRows = payload.shape[0];
    const nCols = payload.shape[1];
    const labels = payload.labels;
    const units = payload.units;

    function decodeBytes(encoded) {
      const binary = atob(encoded);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
      return bytes;
    }

    function decodeFloat32(spec) {
      if (!spec || spec.encoding !== "base64" || spec.dtype !== "<f4") {
        throw new Error("Expected a base64 little-endian float32 payload.");
      }
      const bytes = decodeBytes(spec.data);
      const count = bytes.byteLength / 4;
      const output = new Float32Array(count);
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      for (let i = 0; i < count; i += 1) output[i] = view.getFloat32(i * 4, true);
      return output;
    }

    function decodeUint8(spec) {
      if (!spec || spec.encoding !== "base64" || spec.dtype !== "|u1") {
        throw new Error("Expected a base64 uint8 payload.");
      }
      return decodeBytes(spec.data);
    }

    const decodedMaps = {};
    Object.keys(payload.maps).forEach((name) => {
      if (payload.maps[name] !== null) decodedMaps[name] = decodeFloat32(payload.maps[name]);
    });
    const validMask = decodeUint8(payload.valid_mask);
    const spectra = payload.spectra === null ? null : decodeFloat32(payload.spectra);
    const spectralAxis = payload.spectral_axis;
    const nSpec = spectralAxis === null ? 0 : spectralAxis.length;
    const calibrationDiagnostic = payload.calibration_diagnostic;
    const roiDiagnostic = payload.roi_diagnostic;
    const detectorSnapshots = payload.detector_snapshots;

    function flatIndex(row, col) { return row * nCols + col; }
    function isValid(row, col) {
      return row >= 0 && row < nRows && col >= 0 && col < nCols && validMask[flatIndex(row, col)] === 1;
    }
    function mapValue(name, row, col) {
      const values = decodedMaps[name];
      if (!values) return null;
      const value = values[flatIndex(row, col)];
      return Number.isFinite(value) ? value : null;
    }
    function mapMatrix(name) {
      const values = decodedMaps[name];
      const rows = [];
      for (let row = 0; row < nRows; row += 1) {
        const current = [];
        for (let col = 0; col < nCols; col += 1) {
          const value = values[flatIndex(row, col)];
          current.push(isValid(row, col) && Number.isFinite(value) ? value : null);
        }
        rows.push(current);
      }
      return rows;
    }
    function titleWithUnit(label, unit) { return unit ? `${label} (${unit})` : label; }
    function unitSuffix(unit) { return unit ? ` ${unit}` : ""; }
    function escapeAnnotationText(value) {
      return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    }
    function formatValue(value) {
      if (value === null || !Number.isFinite(value)) return "n/a";
      if (Number.isInteger(value)) return String(value);
      return Number(value).toPrecision(6).replace(/(?:\.0+|(?:(\.\d*?)0+))$/, "$1");
    }
    function formatSignificant(value, digits = 3) {
      if (value === null || !Number.isFinite(value)) return "n/a";
      return Number(value).toPrecision(digits).replace(/(?:\.0+|(?:(\.\d*?)0+))$/, "$1");
    }

    function addSummaryCard(container, heading, body, warning = false) {
      const card = document.createElement("div");
      if (warning) card.classList.add("warning");
      const title = document.createElement("strong");
      title.textContent = heading;
      const text = document.createElement("span");
      text.textContent = ` ${body}`;
      card.appendChild(title);
      card.appendChild(text);
      container.appendChild(card);
    }

    function packedMatrix(spec, rows, cols) {
      const values = decodeFloat32(spec);
      const matrix = [];
      for (let row = 0; row < rows; row += 1) {
        const current = [];
        const start = row * cols;
        for (let col = 0; col < cols; col += 1) {
          const value = values[start + col];
          current.push(Number.isFinite(value) ? value : null);
        }
        matrix.push(current);
      }
      return matrix;
    }

    function renderDetectorSnapshots() {
      if (detectorSnapshots === null) return;
      const section = document.getElementById("detector-snapshot-section");
      const snapshotGd = document.getElementById("detector-snapshot-plot");
      const rows = detectorSnapshots.shape[0];
      const cols = detectorSnapshots.shape[1];
      const xPixels = Array.from({length: cols}, (_value, index) => index);
      const yPixels = Array.from({length: rows}, (_value, index) => index);
      const frames = detectorSnapshots.frames;
      const snapshotLabels = detectorSnapshots.labels;
      const ranges = detectorSnapshots.ranges;
      const common = {
        type: "heatmap", x: xPixels, y: yPixels, colorscale: "Magma",
        connectgaps: false, hoverongaps: false
      };
      const traces = [
        {
          ...common, name: `Data frame ${frames.data}`, z: packedMatrix(detectorSnapshots.data, rows, cols),
          zmin: ranges.data[0], zmax: ranges.data[1], xaxis: "x", yaxis: "y",
          colorbar: {title: {text: "Data"}, x: 0.292, thickness: 9},
          hovertemplate: "Detector x: %{x}<br>Detector y: %{y}<br>Data: %{z:.6g}<extra></extra>"
        },
        {
          ...common, name: `Flat frame ${frames.flat}`, z: packedMatrix(detectorSnapshots.flat, rows, cols),
          zmin: ranges.flat[0], zmax: ranges.flat[1], xaxis: "x2", yaxis: "y2",
          colorbar: {title: {text: "Flat"}, x: 0.657, thickness: 9},
          hovertemplate: "Detector x: %{x}<br>Detector y: %{y}<br>Flat: %{z:.6g}<extra></extra>"
        },
        {
          ...common, name: `Mux frame ${frames.mux}`, z: packedMatrix(detectorSnapshots.mux, rows, cols),
          zmin: ranges.mux[0], zmax: ranges.mux[1], xaxis: "x3", yaxis: "y3",
          colorbar: {title: {text: "Mux"}, x: 1.018, thickness: 9},
          hovertemplate: "Detector x: %{x}<br>Detector y: %{y}<br>Mux: %{z:.6g}<extra></extra>"
        }
      ];
      const pixelAxis = (domain, anchor) => ({
        domain, anchor, title: {text: "Detector x pixel"}, showgrid: false, zeroline: false,
        constrain: "domain"
      });
      const pixelYAxis = (anchor) => ({
        domain: [0.0, 1.0], anchor, title: {text: "Detector y pixel"},
        autorange: "reversed", showgrid: false, zeroline: false,
        scaleanchor: anchor, scaleratio: 1,
        constrain: "domain"
      });
      const annotations = [
        {text: `<b>Data frame ${frames.data}</b><br><span style="font-size:9px">${escapeAnnotationText(snapshotLabels.data)}</span>`, x: 0.1375, y: 1.105, xref: "paper", yref: "paper", showarrow: false, font: {size: 15}},
        {text: `<b>Flat frame ${frames.flat}</b><br><span style="font-size:9px">${escapeAnnotationText(snapshotLabels.flat)}</span>`, x: 0.5025, y: 1.105, xref: "paper", yref: "paper", showarrow: false, font: {size: 15}},
        {text: `<b>Mux frame ${frames.mux}</b><br><span style="font-size:11px">log(mean flat / data)</span>`, x: 0.865, y: 1.105, xref: "paper", yref: "paper", showarrow: false, font: {size: 15}}
      ];
      const shapes = [];
      const roi = detectorSnapshots.roi;
      if (roi !== null) {
        const left = 0;
        const right = cols - 1;
        const centerLeft = roi.center_row_at_col0;
        const centerRight = centerLeft + roi.slope_per_col * right;
        const topLeft = centerLeft - roi.half_width;
        const topRight = centerRight - roi.half_width;
        const bottomLeft = centerLeft + roi.half_width;
        const bottomRight = centerRight + roi.half_width;
        const labelX = Math.min(12, right);
        const labelY = centerLeft + roi.slope_per_col * labelX;
        const path = `M ${left},${topLeft} L ${right},${topRight} L ${right},${bottomRight} L ${left},${bottomLeft} Z`;
        [["x", "y"], ["x2", "y2"], ["x3", "y3"]].forEach(([xref, yref]) => {
          shapes.push({
            type: "path", path, xref, yref, layer: "above",
            fillcolor: "rgba(34, 211, 238, 0.14)",
            line: {color: "#22d3ee", width: 3}
          });
          annotations.push({
            text: `<b>${escapeAnnotationText(roi.label)}</b>`,
            x: labelX, y: labelY, xref, yref,
            xanchor: "left", yanchor: "middle", showarrow: false,
            bgcolor: "rgba(5, 5, 9, 0.76)", bordercolor: "#22d3ee", borderwidth: 1,
            borderpad: 4, font: {size: 10, color: "#ffffff"}
          });
        });
      }
      const snapshotLayout = {
        height: 575, autosize: true, paper_bgcolor: "#ffffff", plot_bgcolor: "#050509",
        margin: {t: 78, r: 94, b: 70, l: 62},
        font: {family: "Arial, sans-serif", size: 11, color: "#172033"},
        dragmode: "zoom", hovermode: "closest", showlegend: false,
        xaxis: pixelAxis([0.0, 0.275], "y"),
        yaxis: pixelYAxis("x"),
        xaxis2: pixelAxis([0.365, 0.64], "y2"),
        yaxis2: pixelYAxis("x2"),
        xaxis3: pixelAxis([0.73, 1.0], "y3"),
        yaxis3: pixelYAxis("x3"),
        annotations, shapes
      };
      document.getElementById("detector-snapshot-data-source").textContent = `Data: ${snapshotLabels.data}`;
      document.getElementById("detector-snapshot-flat-source").textContent = `Flat: ${snapshotLabels.flat}`;
      document.getElementById("detector-snapshot-mux-source").textContent = `Mux: ${snapshotLabels.mux}`;
      section.hidden = false;
      Plotly.newPlot(snapshotGd, traces, snapshotLayout, {
        responsive: true, displaylogo: false, scrollZoom: true
      });
    }

    function renderCalibrationDiagnostic() {
      if (calibrationDiagnostic === null) return;
      const section = document.getElementById("calibration-diagnostic-section");
      const plot = document.getElementById("calibration-diagnostic-plot");
      const summary = document.getElementById("calibration-diagnostic-summary");
      const metadata = calibrationDiagnostic.metadata || {};
      const traces = [
        {
          type: "scattergl", mode: "lines", name: calibrationDiagnostic.experimental_label,
          x: calibrationDiagnostic.experimental_energy_eV,
          y: calibrationDiagnostic.experimental_normalized,
          line: {color: "#1769aa", width: 2.2},
          hovertemplate: "%{x:.4f} eV<br>Experimental: %{y:.6g}<extra></extra>"
        },
        {
          type: "scattergl", mode: "lines", name: calibrationDiagnostic.reference_label,
          x: calibrationDiagnostic.reference_energy_eV,
          y: calibrationDiagnostic.reference_normalized,
          line: {color: "#d97706", width: 2.0},
          hovertemplate: "%{x:.4f} eV<br>Reference: %{y:.6g}<extra></extra>"
        }
      ];
      const layout = {
        height: 500, autosize: true, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
        margin: {t: 60, r: 28, b: 62, l: 70},
        font: {family: "Arial, sans-serif", size: 12, color: "#172033"},
        hovermode: "x unified", dragmode: "zoom",
        title: {
          text: `<b>${escapeAnnotationText(metadata.element || "Foil")} ${escapeAnnotationText(metadata.edge || "")} calibration overlay</b><br>`
            + `<span style="font-size:11px">measured reference axis retained; declared E0 shown separately</span>`,
          x: 0.5, xanchor: "center"
        },
        xaxis: {title: {text: "Energy (eV)"}, showgrid: true, gridcolor: "#e5e7eb"},
        yaxis: {title: {text: "Normalized absorption (a.u.)"}, showgrid: true, gridcolor: "#e5e7eb"},
        legend: {orientation: "h", x: 0, y: 1.02, xanchor: "left", yanchor: "bottom"},
        shapes: [{
          type: "line", x0: calibrationDiagnostic.declared_e0_eV,
          x1: calibrationDiagnostic.declared_e0_eV, y0: 0, y1: 1,
          xref: "x", yref: "paper", line: {color: "#111827", width: 1.5, dash: "dash"}
        }],
        annotations: [{
          text: `Declared E0 = ${formatValue(calibrationDiagnostic.declared_e0_eV)} eV`,
          x: calibrationDiagnostic.declared_e0_eV, y: 0.04,
          xref: "x", yref: "paper", xanchor: "left", showarrow: false,
          font: {size: 10, color: "#111827"}
        }]
      };
      section.hidden = false;
      Plotly.newPlot(plot, traces, layout, {
        responsive: true, displaylogo: false, scrollZoom: true
      });
      const split = metadata.split_half || {};
      const qualityGate = metadata.quality_gate || {};
      addSummaryCard(summary, "Status:", `${metadata.status || "unknown"} · ${qualityGate.decision || "not recorded"}`, String(metadata.status || "").includes("warning") || String(metadata.status || "").includes("provisional"));
      addSummaryCard(summary, "Affine model:", `E = ${formatValue(metadata.slope_eV_per_pixel)} × pixel + ${formatValue(metadata.intercept_eV)} eV`);
      addSummaryCard(summary, "Overlay QC:", `derivative correlation ${formatValue(metadata.derivative_correlation)} · spectrum MSE ${formatValue(metadata.spectrum_mse)}`);
      addSummaryCard(summary, "Feature QC:", `${formatValue(metadata.feature_count)} matches · RMSE ${formatValue(metadata.feature_rmse_eV)} eV · held-out ${formatValue(metadata.heldout_feature_rmse_eV)} eV`, Number(metadata.heldout_feature_rmse_eV) > 1);
      addSummaryCard(summary, "Split-half stability:", `maximum mapping-axis difference ${formatValue(split.maximum_mapping_axis_difference_eV)} eV`);
      addSummaryCard(summary, "Foil/reference:", `${calibrationDiagnostic.experimental_label} · ${calibrationDiagnostic.reference_label}`);
      const warnings = Array.isArray(metadata.warnings) ? metadata.warnings : [];
      if (warnings.length) addSummaryCard(summary, "QC warnings:", warnings.join(" "), true);
    }

    function renderRoiDiagnostic() {
      if (roiDiagnostic === null) return;
      const section = document.getElementById("roi-diagnostic-section");
      const plot = document.getElementById("roi-diagnostic-plot");
      const summary = document.getElementById("roi-diagnostic-summary");
      const rows = roiDiagnostic.shape[0];
      const cols = roiDiagnostic.shape[1];
      const yPixels = Array.from({length: rows}, (_value, index) => index);
      const imageValueTitle = escapeAnnotationText(titleWithUnit(
        roiDiagnostic.image_value_label, roiDiagnostic.image_value_unit
      ));
      const imageValueSuffix = escapeAnnotationText(
        unitSuffix(roiDiagnostic.image_value_unit)
      );
      const heatmapCommon = {
        type: "heatmap", x: roiDiagnostic.detector_columns, y: yPixels,
        colorscale: "Magma", connectgaps: false, hoverongaps: false
      };
      const traces = [
        {
          ...heatmapCommon, z: packedMatrix(roiDiagnostic.foil_flat_image, rows, cols),
          zmin: roiDiagnostic.ranges.foil_flat[0], zmax: roiDiagnostic.ranges.foil_flat[1],
          name: "Foil flat", xaxis: "x", yaxis: "y", showscale: false,
          hovertemplate: `Detector x: %{x}<br>Detector y: %{y}<br>${imageValueTitle}: %{z:.6g}${imageValueSuffix}<extra>Foil flat</extra>`
        },
        {
          ...heatmapCommon, z: packedMatrix(roiDiagnostic.mapping_flat_image, rows, cols),
          zmin: roiDiagnostic.ranges.mapping_flat[0], zmax: roiDiagnostic.ranges.mapping_flat[1],
          name: "Mapping flat", xaxis: "x2", yaxis: "y2",
          colorbar: {title: {text: imageValueTitle}, x: 1.015, y: 0.76, len: 0.48, thickness: 10},
          hovertemplate: `Detector x: %{x}<br>Detector y: %{y}<br>${imageValueTitle}: %{z:.6g}${imageValueSuffix}<extra>Mapping flat</extra>`
        },
        {
          type: "scattergl", mode: "lines", name: "Applied ROI", showlegend: true,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.applied_top_rows,
          line: {color: "#22d3ee", width: 2}, xaxis: "x", yaxis: "y", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Applied ROI", showlegend: false,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.applied_bottom_rows,
          line: {color: "#22d3ee", width: 2}, xaxis: "x", yaxis: "y", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Applied ROI", showlegend: false,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.applied_top_rows,
          line: {color: "#22d3ee", width: 2}, xaxis: "x2", yaxis: "y2", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Applied ROI", showlegend: false,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.applied_bottom_rows,
          line: {color: "#22d3ee", width: 2}, xaxis: "x2", yaxis: "y2", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Independent mapping-flat fit", showlegend: true,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.mapping_fit_top_rows,
          line: {color: "#facc15", width: 2, dash: "dash"}, xaxis: "x2", yaxis: "y2", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Independent mapping-flat fit", showlegend: false,
          x: roiDiagnostic.detector_columns, y: roiDiagnostic.mapping_fit_bottom_rows,
          line: {color: "#facc15", width: 2, dash: "dash"}, xaxis: "x2", yaxis: "y2", hoverinfo: "skip"
        },
        {
          type: "scattergl", mode: "lines", name: "Integrated foil μ before calibration",
          x: roiDiagnostic.foil_spectrum_pixels, y: roiDiagnostic.foil_spectrum_mu,
          line: {color: "#1769aa", width: 2}, xaxis: "x3", yaxis: "y3",
          hovertemplate: "Detector pixel: %{x}<br>μ: %{y:.6g}<extra></extra>"
        }
      ];
      const detectorXAxis = (domain, anchor) => ({
        domain, anchor, title: {text: "Detector x pixel"}, showgrid: false, zeroline: false
      });
      const detectorYAxis = (anchor) => ({
        domain: [0.45, 1.0], anchor, title: {text: "Detector y pixel"},
        autorange: "reversed", showgrid: false, zeroline: false
      });
      const layout = {
        height: 790, autosize: true, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
        margin: {t: 86, r: 84, b: 66, l: 70},
        font: {family: "Arial, sans-serif", size: 11, color: "#172033"},
        hovermode: "closest", dragmode: "zoom",
        legend: {orientation: "h", x: 0.5, xanchor: "center", y: 1.12, yanchor: "bottom"},
        xaxis: detectorXAxis([0.0, 0.46], "y"),
        yaxis: detectorYAxis("x"),
        xaxis2: detectorXAxis([0.54, 1.0], "y2"),
        yaxis2: detectorYAxis("x2"),
        xaxis3: {domain: [0.08, 0.94], anchor: "y3", title: {text: "Detector pixel (before energy calibration)"}, showgrid: true, gridcolor: "#e5e7eb"},
        yaxis3: {domain: [0.0, 0.30], anchor: "x3", title: {text: "ROI-integrated μ (a.u.)"}, showgrid: true, gridcolor: "#e5e7eb"},
        annotations: [
          {text: `<b>Foil flat</b><br><span style="font-size:9px">${escapeAnnotationText(roiDiagnostic.foil_flat_label)}</span>`, x: 0.23, y: 1.075, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}},
          {text: `<b>Mapping flat transfer check</b><br><span style="font-size:9px">${escapeAnnotationText(roiDiagnostic.mapping_flat_label)}</span>`, x: 0.77, y: 1.075, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}},
          {text: `<b>Integrated foil spectrum before calibration</b><br><span style="font-size:9px">${escapeAnnotationText(roiDiagnostic.foil_label)}</span>`, x: 0.5, y: 0.34, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}}
        ]
      };
      section.hidden = false;
      Plotly.newPlot(plot, traces, layout, {
        responsive: true, displaylogo: false, scrollZoom: true
      });
      const metadata = roiDiagnostic.metadata || {};
      const applied = metadata.applied_roi || {};
      const comparison = metadata.foil_fit_to_mapping_fit_comparison || {};
      addSummaryCard(summary, "Applied saved ROI:", `center0 ${formatValue(applied.center_row_at_col0)} px · slope ${formatValue(applied.slope_per_col)} row/column · half-width ${formatValue(applied.half_width)} px`);
      addSummaryCard(summary, "Foil→mapping beam-fit drift:", `maximum endpoint shift ${formatValue(comparison.maximum_absolute_endpoint_shift_pixels)} px · fit-mask IoU ${formatValue(comparison.binary_mask_iou)}`);
      addSummaryCard(summary, "Saved-ROI containment:", `${formatValue(100 * Number(metadata.mapping_fit_fraction_inside_applied_roi))}% of the independent mapping-fit mask is inside the applied ROI · minimum boundary margin ${formatValue(metadata.minimum_mapping_fit_boundary_margin_pixels)} px`);
      addSummaryCard(summary, "Flat stability:", `foil CV ${formatValue(metadata.foil_flat_integrated_frame_cv)} · mapping CV ${formatValue(metadata.mapping_flat_integrated_frame_cv)}`);
      addSummaryCard(summary, "Flat-profile agreement:", `foil-to-mapping correlation ${formatValue(metadata.foil_flat_to_mapping_flat_profile_correlation)}`);
      addSummaryCard(summary, "Interpretation:", metadata.note || "Cyan is applied; yellow dashed is an independent transfer check.");
    }

    function spectrumAt(row, col) {
      if (spectra === null || !isValid(row, col)) return null;
      const start = flatIndex(row, col) * nSpec;
      return Array.from(spectra.subarray(start, start + nSpec), (value) => Number.isFinite(value) ? value : null);
    }
    function derivativeOf(values) {
      if (values === null) return [];
      if (values.length === 1) return [0.0];
      const derivative = new Array(values.length).fill(null);
      function slope(left, right) {
        const y0 = values[left];
        const y1 = values[right];
        const dx = spectralAxis[right] - spectralAxis[left];
        if (y0 === null || y1 === null || !Number.isFinite(dx) || dx === 0) return null;
        return (y1 - y0) / dx;
      }
      derivative[0] = slope(0, 1);
      for (let i = 1; i < values.length - 1; i += 1) derivative[i] = slope(i - 1, i + 1);
      derivative[values.length - 1] = slope(values.length - 2, values.length - 1);
      return derivative;
    }

    const MAX_COMPARE_PIXELS = 6;
    const COMPARISON_STYLES = [
      {color: "#008c95", dash: "solid"},
      {color: "#c24178", dash: "solid"},
      {color: "#708200", dash: "solid"},
      {color: "#6d5bd0", dash: "solid"},
      {color: "#8b5e34", dash: "solid"}
    ];

    let selected = payload.initial_selection === null ? null : {
      row: payload.initial_selection[0], col: payload.initial_selection[1]
    };
    let selectedMu = selected === null ? null : spectrumAt(selected.row, selected.col);
    let selectedDerivative = derivativeOf(selectedMu);
    let compareMode = false;
    let comparisonPoints = [];
    const initialEdgePosition = selected === null ? null : mapValue("edge_position", selected.row, selected.col);
    const markerX = selected === null ? [] : [payload.x[selected.col]];
    const markerY = selected === null ? [] : [payload.y[selected.row]];

    const SIGNED_SHIFT_COLORSCALE = [
      [0.0, "#1769aa"],
      [0.5, "#f3f4f6"],
      [1.0, "#d97706"]
    ];
    const frameCustomData = decodedMaps.frame_index ? mapMatrix("frame_index") : null;
    const frameHoverLine = decodedMaps.frame_index
      ? `<br>${labels.frame_index}: %{customdata:.6g}${unitSuffix(units.frame_index)}`
      : "";

    const jumpTrace = {
      type: "heatmap", name: labels.edge_jump, x: payload.x, y: payload.y,
      z: mapMatrix("edge_jump"), colorscale: "Viridis", connectgaps: false,
      zmin: payload.ranges.edge_jump[0], zmax: payload.ranges.edge_jump[1],
      customdata: frameCustomData,
      colorbar: {title: {text: units.edge_jump || ""}, x: 0.455, y: 0.765, yanchor: "middle", len: 0.45, thickness: 11},
      hovertemplate: `${labels.x}: %{x}${unitSuffix(units.x)}<br>${labels.y}: %{y}${unitSuffix(units.y)}<br>${labels.edge_jump}: %{z:.6g}${unitSuffix(units.edge_jump)}${frameHoverLine}<extra></extra>`,
      xaxis: "x", yaxis: "y"
    };
    const shiftTrace = {
      type: "heatmap", name: labels.edge_shift, x: payload.x, y: payload.y,
      z: mapMatrix("edge_shift"), colorscale: SIGNED_SHIFT_COLORSCALE, connectgaps: false,
      zmin: payload.ranges.edge_shift[0], zmax: payload.ranges.edge_shift[1],
      customdata: frameCustomData,
      colorbar: {title: {text: units.edge_shift || ""}, x: 1.015, y: 0.765, yanchor: "middle", len: 0.45, thickness: 11},
      hovertemplate: `${labels.x}: %{x}${unitSuffix(units.x)}<br>${labels.y}: %{y}${unitSuffix(units.y)}<br>${labels.edge_shift}: %{z:.6g}${unitSuffix(units.edge_shift)}${frameHoverLine}<extra></extra>`,
      xaxis: "x2", yaxis: "y2"
    };
    function selectionMarker(xaxis, yaxis) {
      return {
        type: "scatter", mode: "markers+text", x: markerX, y: markerY,
        text: selected === null ? [] : [""], textposition: "middle center",
        textfont: {color: "#ffffff", size: 10},
        marker: {symbol: "circle-open", size: 16, color: "#111827", line: {color: "#ffffff", width: 3}},
        customdata: selected === null ? [] : [[selected.row, selected.col]],
        hovertemplate: "row %{customdata[0]}, column %{customdata[1]}"
          + `<br>${labels.x}: %{customdata[2]:.6g}${unitSuffix(units.x)}`
          + `<br>${labels.y}: %{customdata[3]:.6g}${unitSuffix(units.y)}`
          + `<br>${labels.edge_jump}: %{customdata[4]:.6g}${unitSuffix(units.edge_jump)}`
          + `<br>${labels.derivative_peak}: %{customdata[5]:.6g}${unitSuffix(units.derivative_peak)}`
          + `<br>${labels.edge_position}: %{customdata[6]:.6g}${unitSuffix(units.edge_position)}`
          + `<br>${labels.edge_shift}: %{customdata[7]:.6g}${unitSuffix(units.edge_shift)}`
          + `<br>${labels.frame_index}: %{customdata[8]:.6g}${unitSuffix(units.frame_index)}`
          + "<extra>Active / compared pixel</extra>",
        showlegend: false, xaxis, yaxis
      };
    }
    const spectrumTrace = {
      type: "scattergl", mode: "lines", name: labels.spectrum,
      x: spectralAxis || [], y: selectedMu || [],
      line: {color: "#1769aa", width: 2}, xaxis: "x3", yaxis: "y3",
      hovertemplate: `%{x:.6g}${unitSuffix(units.spectral_axis)}<br>%{y:.6g}${unitSuffix(units.spectrum)}<extra>${labels.spectrum}</extra>`
    };
    const derivativeTrace = {
      type: "scattergl", mode: "lines", name: labels.derivative,
      x: spectralAxis || [], y: selectedDerivative,
      line: {color: "#d97706", width: 1.7, dash: "dot"}, xaxis: "x3", yaxis: "y4",
      hovertemplate: `%{x:.6g}${unitSuffix(units.spectral_axis)}<br>%{y:.6g}${unitSuffix(units.derivative)}<extra>${labels.derivative}</extra>`
    };
    function comparisonTrace(index) {
      const style = COMPARISON_STYLES[index];
      return {
        type: "scattergl", mode: "lines", name: `Compared pixel #${index + 1}`,
        x: spectralAxis || [], y: [], visible: false, showlegend: true,
        line: {color: style.color, width: 2.2, dash: style.dash},
        xaxis: "x3", yaxis: "y3",
        hovertemplate: `%{x:.6g}${unitSuffix(units.spectral_axis)}<br>%{y:.6g}${unitSuffix(units.spectrum)}`
          + `<br>row %{meta[0]}, column %{meta[1]}`
          + `<br>${labels.x}: %{meta[2]:.6g}${unitSuffix(units.x)}`
          + `<br>${labels.y}: %{meta[3]:.6g}${unitSuffix(units.y)}`
          + `<br>${labels.edge_jump}: %{meta[4]:.6g}${unitSuffix(units.edge_jump)}`
          + `<br>${labels.derivative_peak}: %{meta[5]:.6g}${unitSuffix(units.derivative_peak)}`
          + `<br>${labels.edge_position}: %{meta[6]:.6g}${unitSuffix(units.edge_position)}`
          + `<br>${labels.edge_shift}: %{meta[7]:.6g}${unitSuffix(units.edge_shift)}`
          + `<br>${labels.frame_index}: %{meta[8]:.6g}${unitSuffix(units.frame_index)}`
          + `<extra>%{fullData.name}</extra>`
      };
    }
    const comparisonTraces = Array.from(
      {length: COMPARISON_STYLES.length}, (_value, index) => comparisonTrace(index)
    );
    function edgePositionShape(value) {
      return {
        name: "selected-edge-position-marker", type: "line", xref: "x3", yref: "y3 domain",
        x0: value === null ? 0 : value, x1: value === null ? 0 : value,
        y0: 0, y1: 1, visible: value !== null,
        line: {color: "#344054", width: 1.8, dash: "dash"}
      };
    }
    function edgeStepAnnotationText() {
      const label = escapeAnnotationText(labels.edge_jump);
      const unit = units.edge_jump ? ` ${escapeAnnotationText(units.edge_jump)}` : "";
      if (selected === null) return `<b>${label}: n/a</b>`;
      const value = mapValue("edge_jump", selected.row, selected.col);
      const auxiliaryUnit = units.derivative_peak
        ? ` ${escapeAnnotationText(units.derivative_peak)}` : "";
      const auxiliary = decodedMaps.derivative_peak
        ? ` · ${escapeAnnotationText(labels.derivative_peak)}: ${formatSignificant(mapValue("derivative_peak", selected.row, selected.col))}${auxiliaryUnit}`
        : "";
      return `<b>${label}: ${formatSignificant(value)}${unit}${auxiliary}</b>`
        + `<br><span style="font-size:10px">row ${selected.row}, column ${selected.col}</span>`;
    }
    function edgeStepAnnotation() {
      return {
        name: "selected-edge-step-amplitude", text: edgeStepAnnotationText(),
        x: 0.012, y: 0.305, xref: "paper", yref: "paper",
        xanchor: "left", yanchor: "top", align: "left", showarrow: false,
        bgcolor: "rgba(255, 255, 255, 0.90)", bordercolor: "#9aa7b5",
        borderwidth: 1, borderpad: 5, font: {size: 11, color: "#172033"}
      };
    }

    const layout = {
      height: 900, autosize: true, paper_bgcolor: "#ffffff", plot_bgcolor: "#eef2f6",
      margin: {t: 76, r: 92, b: 72, l: 74}, font: {family: "Arial, sans-serif", size: 12, color: "#172033"},
      dragmode: "zoom", hovermode: "closest", uirevision: "dxas-mapping-report",
      showlegend: spectra !== null,
      legend: {orientation: "h", x: 0.5, xanchor: "center", y: 0.39, yanchor: "bottom"},
      xaxis: {domain: [0.0, 0.42], anchor: "y", title: {text: titleWithUnit(labels.x, units.x)}, showgrid: false, zeroline: false},
      yaxis: {domain: [0.53, 1.0], anchor: "x", title: {text: titleWithUnit(labels.y, units.y)}, showgrid: false, zeroline: false, ...(payload.equal_spatial_scale ? {scaleanchor: "x", scaleratio: 1} : {})},
      xaxis2: {domain: [0.58, 1.0], anchor: "y2", title: {text: titleWithUnit(labels.x, units.x)}, showgrid: false, zeroline: false},
      yaxis2: {domain: [0.53, 1.0], anchor: "x2", title: {text: titleWithUnit(labels.y, units.y)}, showgrid: false, zeroline: false, ...(payload.equal_spatial_scale ? {scaleanchor: "x2", scaleratio: 1} : {})},
      xaxis3: {domain: [0.0, 1.0], anchor: "y3", title: {text: titleWithUnit(labels.spectral_axis, units.spectral_axis)}, showgrid: true, gridcolor: "#e6eaf0", zeroline: false},
      yaxis3: {domain: [0.0, 0.32], anchor: "x3", title: {text: titleWithUnit(labels.spectrum, units.spectrum)}, showgrid: true, gridcolor: "#e6eaf0", zeroline: false},
      yaxis4: {overlaying: "y3", anchor: "x3", side: "right", title: {text: titleWithUnit(labels.derivative, units.derivative)}, showgrid: false, zeroline: false},
      shapes: decodedMaps.edge_position ? [edgePositionShape(initialEdgePosition)] : [],
      annotations: [
        {text: `<b>${labels.edge_jump}</b>`, x: 0.21, y: 1.07, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}},
        {text: `<b>${labels.edge_shift}</b>`, x: 0.79, y: 1.07, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}},
        {text: spectra === null ? "<b>Selected spectrum unavailable</b>" : `<b>${labels.spectrum} and ${labels.derivative}</b>`, x: 0.5, y: 0.36, xref: "paper", yref: "paper", showarrow: false, font: {size: 14}},
        edgeStepAnnotation()
      ]
    };

    function appendInfo(label, value, unit) {
      const item = document.createElement("span");
      item.className = "selection-item";
      item.textContent = `${label}: ${formatValue(value)}${value === null ? "" : unitSuffix(unit)}`;
      info.appendChild(item);
    }
    function updateInfo() {
      info.replaceChildren();
      const heading = document.createElement("span");
      heading.className = "selection-heading";
      if (selected === null) {
        heading.textContent = "No valid mapping point";
        info.appendChild(heading);
        return;
      }
      heading.textContent = `Selected row ${selected.row}, column ${selected.col}`;
      info.appendChild(heading);
      appendInfo(labels.x, payload.x[selected.col], units.x);
      appendInfo(labels.y, payload.y[selected.row], units.y);
      appendInfo(labels.edge_jump, mapValue("edge_jump", selected.row, selected.col), units.edge_jump);
      appendInfo(labels.edge_shift, mapValue("edge_shift", selected.row, selected.col), units.edge_shift);
      if (decodedMaps.edge_position) appendInfo(labels.edge_position, mapValue("edge_position", selected.row, selected.col), units.edge_position);
      if (decodedMaps.derivative_peak) appendInfo(labels.derivative_peak, mapValue("derivative_peak", selected.row, selected.col), units.derivative_peak);
      if (decodedMaps.frame_index) appendInfo(labels.frame_index, mapValue("frame_index", selected.row, selected.col), units.frame_index);
    }

    function comparisonPoint(row, col) {
      return {
        row, col, mu: spectrumAt(row, col),
        edgeStep: mapValue("edge_jump", row, col),
        edgeSnr: mapValue("derivative_peak", row, col),
        edgePosition: mapValue("edge_position", row, col),
        edgeShift: mapValue("edge_shift", row, col),
        frameIndex: mapValue("frame_index", row, col)
      };
    }
    function samePoint(point, row, col) {
      return point !== null && point.row === row && point.col === col;
    }
    function setSelectedPoint(row, col) {
      selected = {row, col};
      selectedMu = spectrumAt(row, col);
      selectedDerivative = derivativeOf(selectedMu);
    }
    function comparisonMeta(point) {
      return [
        point.row, point.col, payload.x[point.col], payload.y[point.row],
        point.edgeStep, point.edgeSnr, point.edgePosition, point.edgeShift,
        point.frameIndex
      ];
    }
    function comparisonTraceName(point, index) {
      return `#${index + 1} r${point.row} c${point.col} · Δμ ${formatSignificant(point.edgeStep)}`;
    }
    function renderSelectionMarkers() {
      const active = selected === null ? [] : [comparisonPoint(selected.row, selected.col)];
      const points = active.concat(comparisonPoints);
      const xs = points.map((point) => payload.x[point.col]);
      const ys = points.map((point) => payload.y[point.row]);
      const texts = points.map((_point, index) => index === 0 ? "" : String(index));
      const colors = points.map((_point, index) => index === 0
        ? "#111827" : COMPARISON_STYLES[index - 1].color);
      const symbols = points.map((_point, index) => index === 0 ? "circle-open" : "circle");
      const sizes = points.map((_point, index) => index === 0 ? 17 : 18);
      const customdata = points.map(comparisonMeta);
      Plotly.restyle(gd, {
        x: [xs, xs], y: [ys, ys], text: [texts, texts],
        customdata: [customdata, customdata],
        "marker.color": [colors, colors],
        "marker.symbol": [symbols, symbols],
        "marker.size": [sizes, sizes]
      }, [2, 3]);
    }
    function renderComparisonTraces() {
      const indices = COMPARISON_STYLES.map((_style, index) => 6 + index);
      Plotly.restyle(gd, {
        x: indices.map((_traceIndex, index) => comparisonPoints[index] ? (spectralAxis || []) : []),
        y: indices.map((_traceIndex, index) => comparisonPoints[index]?.mu || []),
        name: indices.map((_traceIndex, index) => comparisonPoints[index]
          ? comparisonTraceName(comparisonPoints[index], index)
          : `Compared pixel #${index + 1}`),
        meta: indices.map((_traceIndex, index) => comparisonPoints[index]
          ? comparisonMeta(comparisonPoints[index]) : []),
        visible: indices.map((_traceIndex, index) => Boolean(comparisonPoints[index]))
      }, indices);
    }
    function updateCompareControls(message = "") {
      compareButton.disabled = spectra === null;
      compareButton.setAttribute("aria-pressed", String(compareMode));
      compareButton.textContent = compareMode ? "Finish comparing" : "Compare pixels";
      clearComparisonButton.disabled = comparisonPoints.length === 0;
      const total = (selected === null ? 0 : 1) + comparisonPoints.length;
      if (message) {
        compareStatus.textContent = message;
      } else if (compareMode) {
        compareStatus.textContent = `Selecting pixels: ${total}/${MAX_COMPARE_PIXELS}. Click either map to make a new active pixel and keep the previous spectrum.`;
      } else if (comparisonPoints.length > 0) {
        compareStatus.textContent = `Comparing ${total} pixels. The derivative, dashed edge marker, info, and CSV belong to the active pixel.`;
      } else {
        compareStatus.textContent = "Compare mode is off. CSV exports the currently selected pixel.";
      }
    }
    function renderSpectrumState(message = "") {
      const activeName = selected === null ? labels.spectrum
        : `Active r${selected.row} c${selected.col} · ${labels.spectrum}`;
      Plotly.restyle(gd, {
        x: [spectralAxis || []], y: [selectedMu || []],
        name: [activeName], visible: [selectedMu !== null]
      }, [4]);
      Plotly.restyle(gd, {
        x: [spectralAxis || []], y: [selectedDerivative],
        name: [selected === null ? labels.derivative : `Active r${selected.row} c${selected.col} · ${labels.derivative}`],
        visible: [selectedMu !== null]
      }, [5]);
      renderSelectionMarkers();
      renderComparisonTraces();
      const total = (selected === null ? 0 : 1) + comparisonPoints.length;
      const spectrumTitle = comparisonPoints.length > 0
        ? `<b>${escapeAnnotationText(labels.spectrum)} comparison · ${total} pixels</b><br><span style="font-size:10px">Derivative and dashed edge marker: active pixel only</span>`
        : (spectra === null ? "<b>Selected spectrum unavailable</b>"
          : `<b>${escapeAnnotationText(labels.spectrum)} and ${escapeAnnotationText(labels.derivative)}</b>`);
      const relayout = {
        "yaxis3.autorange": true,
        "yaxis4.autorange": true,
        "annotations[2].text": spectrumTitle,
        "annotations[3].text": edgeStepAnnotationText()
      };
      if (decodedMaps.edge_position) {
        const edgePosition = selected === null ? null
          : mapValue("edge_position", selected.row, selected.col);
        relayout["shapes[0].x0"] = edgePosition === null ? 0 : edgePosition;
        relayout["shapes[0].x1"] = edgePosition === null ? 0 : edgePosition;
        relayout["shapes[0].visible"] = edgePosition !== null;
      }
      Plotly.relayout(gd, relayout);
      csvButton.disabled = selectedMu === null;
      updateInfo();
      updateCompareControls(message);
    }
    function updateSelection(row, col) {
      if (!isValid(row, col)) return;
      if (compareMode && selected !== null && !samePoint(selected, row, col)) {
        const existing = comparisonPoints.findIndex((point) => samePoint(point, row, col));
        const previousActive = comparisonPoint(selected.row, selected.col);
        if (existing >= 0) {
          comparisonPoints[existing] = previousActive;
        } else if (comparisonPoints.length >= COMPARISON_STYLES.length) {
          updateCompareControls(
            `Comparison limit reached (${MAX_COMPARE_PIXELS} pixels total). Finish or clear the comparison before adding another pixel.`
          );
          return;
        } else {
          comparisonPoints.push(previousActive);
        }
      } else if (!compareMode) {
        comparisonPoints = comparisonPoints.filter((point) => !samePoint(point, row, col));
      }
      setSelectedPoint(row, col);
      renderSpectrumState();
    }

    function clickIndices(point) {
      const number = point.pointNumber !== undefined ? point.pointNumber : point.pointIndex;
      if (Array.isArray(number) && number.length >= 2) return [Number(number[0]), Number(number[1])];
      let col = payload.x.indexOf(point.x);
      let row = payload.y.indexOf(point.y);
      if (row < 0 || col < 0) return null;
      return [row, col];
    }

    function setupRangeControl(name, traceIndex, prefix) {
      const defaults = payload.ranges[name];
      const minInput = document.getElementById(`${prefix}-vmin`);
      const maxInput = document.getElementById(`${prefix}-vmax`);
      const applyButton = document.getElementById(`apply-${prefix}-range`);
      const resetButton = document.getElementById(`reset-${prefix}-range`);
      function fillDefaults() { minInput.value = defaults[0]; maxInput.value = defaults[1]; }
      function apply() {
        const a = Number(minInput.value);
        const b = Number(maxInput.value);
        if (!Number.isFinite(a) || !Number.isFinite(b) || a === b) return;
        Plotly.restyle(gd, {zmin: [Math.min(a, b)], zmax: [Math.max(a, b)], zauto: [false]}, [traceIndex]);
      }
      fillDefaults();
      applyButton.addEventListener("click", apply);
      resetButton.addEventListener("click", () => { fillDefaults(); apply(); });
      [minInput, maxInput].forEach((input) => input.addEventListener("keydown", (event) => { if (event.key === "Enter") apply(); }));
    }

    function csvCell(value) {
      let text = "";
      if (typeof value === "number") text = Number.isFinite(value) ? String(value) : "";
      else if (value !== null && value !== undefined) text = String(value);
      return `"${text.replaceAll('"', '""')}"`;
    }
    csvButton.addEventListener("click", () => {
      if (selected === null || selectedMu === null) return;
      const header = [
        titleWithUnit(labels.spectral_axis, units.spectral_axis),
        titleWithUnit(labels.spectrum, units.spectrum),
        titleWithUnit(labels.derivative, units.derivative)
      ];
      const rows = [header.map(csvCell).join(",")];
      for (let i = 0; i < nSpec; i += 1) rows.push([spectralAxis[i], selectedMu[i], selectedDerivative[i]].map(csvCell).join(","));
      const blob = new Blob([rows.join("\n") + "\n"], {type: "text/csv;charset=utf-8"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `selected_spectrum_row_${selected.row}_col_${selected.col}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    });
    compareButton.addEventListener("click", () => {
      if (spectra === null) return;
      compareMode = !compareMode;
      updateCompareControls();
    });
    clearComparisonButton.addEventListener("click", () => {
      comparisonPoints = [];
      renderSpectrumState();
    });

    renderCalibrationDiagnostic();
    renderRoiDiagnostic();
    renderDetectorSnapshots();
    Plotly.newPlot(
      gd,
      [
        jumpTrace, shiftTrace,
        selectionMarker("x", "y"), selectionMarker("x2", "y2"),
        spectrumTrace, derivativeTrace, ...comparisonTraces
      ],
      layout,
      {responsive: true, displaylogo: false, scrollZoom: true}
    ).then(() => {
      gd.on("plotly_click", (event) => {
        const point = event.points && event.points[0];
        if (!point) return;
        if (point.curveNumber === 2 || point.curveNumber === 3) {
          const markerIndex = Number(
            point.pointNumber !== undefined ? point.pointNumber : point.pointIndex
          );
          if (markerIndex > 0 && comparisonPoints[markerIndex - 1]) {
            const compared = comparisonPoints[markerIndex - 1];
            updateSelection(compared.row, compared.col);
          }
          return;
        }
        if (point.curveNumber !== 0 && point.curveNumber !== 1) return;
        const indices = clickIndices(point);
        if (indices !== null) updateSelection(indices[0], indices[1]);
      });
      setupRangeControl("edge_jump", 0, "edge-jump");
      setupRangeControl("edge_shift", 1, "edge-shift");
      renderSpectrumState();
    });
  })();
  </script>
</body>
</html>
"""


def write_mapping_report(
    output_path: str | os.PathLike[str],
    x: Any,
    y: Any,
    edge_jump: Any,
    edge_shift: Any,
    *,
    edge_position: Any | None = None,
    derivative_peak: Any | None = None,
    valid_mask: Any | None = None,
    frame_index: Any | None = None,
    spectra: Any | None = None,
    spectral_axis: Any | None = None,
    snapshot_data: Any | None = None,
    snapshot_flat: Any | None = None,
    snapshot_mux: Any | None = None,
    snapshot_data_frame: Any | None = None,
    snapshot_flat_frame: Any | None = None,
    snapshot_mux_frame: Any | None = None,
    snapshot_data_label: str | None = None,
    snapshot_flat_label: str | None = None,
    snapshot_mux_label: str | None = None,
    snapshot_roi: Mapping[str, Any] | None = None,
    calibration_diagnostic: Mapping[str, Any] | None = None,
    roi_diagnostic: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
    units: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    title: str | None = None,
    equal_spatial_scale: bool = False,
    plotly_cdn: str | None = None,
) -> Path:
    """Write one linked, interactive HTML report for a 2-D XAS mapping.

    Parameters
    ----------
    output_path
        Destination HTML path. Parent directories are created when needed.
    x, y
        One-dimensional map-coordinate axes. Map arrays use shape
        ``(len(y), len(x))``.
    edge_jump, edge_shift
        Required 2-D absorption-edge jump and edge-shift maps.
    edge_position, derivative_peak, frame_index
        Optional 2-D values shown in the selected-point information panel.
    valid_mask
        Optional boolean map. Invalid points are masked in both heatmaps.
    spectra
        Optional ``(rows, columns, n_spec)`` spectrum cube. It is embedded as
        base64-encoded, explicitly little-endian float32 data.
    spectral_axis
        Required when ``spectra`` is supplied; must be finite, monotonic, and
        contain ``n_spec`` values.
    snapshot_data, snapshot_flat, snapshot_mux
        Optional full-detector images rendered as a separate three-panel
        Plotly figure at the bottom of the report. Supply all three together;
        their two-dimensional shapes must match. Each panel uses its own
        finite-pixel 1st/99th percentile colour range, matching the Chen
        preliminary-report convention.
    snapshot_data_frame, snapshot_flat_frame, snapshot_mux_frame
        Non-negative frame numbers used in the snapshot titles. The mux frame
        defaults to the data frame.
    snapshot_data_label, snapshot_flat_label, snapshot_mux_label
        Optional provenance text shown below the detector panels.
    snapshot_roi
        Optional tilted detector-band geometry highlighted on all three
        snapshot panels. Supply ``center_row_at_col0``, ``slope_per_col``, and
        positive ``half_width`` values; an optional ``label`` is shown inside
        each highlighted band.
    calibration_diagnostic
        Optional calibrated experimental/reference foil curves, declared E0,
        labels, and QC metadata rendered as an interactive overlay.
    roi_diagnostic
        Optional foil/mapping flat images, applied/independent ROI boundaries,
        foil spectrum in detector pixels, and transfer-QC metadata.  It is
        rendered before the raw detector snapshots so those remain the final
        report section. Optional ``image_value_label`` and ``image_value_unit``
        fields describe the supplied detector-image values; no image transform
        is applied by this writer.
    labels, units
        Optional mappings overriding keys such as ``x``, ``y``,
        ``edge_jump``, ``edge_shift``, ``spectral_axis``, ``spectrum``, and
        ``derivative``.
    metadata
        Optional provenance/details displayed in the report and retained in
        the embedded payload.
    title
        Convenience override for ``labels['title']``.
    equal_spatial_scale
        When true, lock X and Y to equal numeric scale in both map panels.
        Use this only when both motor axes share the same physical unit.
    plotly_cdn
        Explicit Plotly.js URL. When omitted, the version bundled with the
        installed Python ``plotly`` package is used to create a pinned CDN URL.

    Returns
    -------
    pathlib.Path
        The written report path.
    """
    x_axis = _as_axis(x, "x")
    y_axis = _as_axis(y, "y")
    map_shape = (int(y_axis.size), int(x_axis.size))
    jump = _as_map(edge_jump, "edge_jump", map_shape)
    shift = _as_map(edge_shift, "edge_shift", map_shape)

    optional_maps: dict[str, np.ndarray | None] = {
        "edge_position": None if edge_position is None else _as_map(edge_position, "edge_position", map_shape),
        "derivative_peak": None if derivative_peak is None else _as_map(derivative_peak, "derivative_peak", map_shape),
        "frame_index": None if frame_index is None else _as_map(frame_index, "frame_index", map_shape),
    }

    if valid_mask is None:
        effective_valid = np.ones(map_shape, dtype=bool)
    else:
        mask = np.asarray(valid_mask)
        if mask.shape != map_shape:
            raise ValueError(f"valid_mask must have shape {map_shape}; got {mask.shape}.")
        effective_valid = mask.astype(bool, copy=False)
    effective_valid = effective_valid & np.isfinite(jump) & np.isfinite(shift)

    spectrum_cube: np.ndarray | None = None
    spectrum_axis: np.ndarray | None = None
    if spectra is None:
        if spectral_axis is not None:
            raise ValueError("spectral_axis may only be supplied together with spectra.")
    else:
        try:
            spectrum_cube = np.asarray(spectra)
        except (TypeError, ValueError) as exc:
            raise TypeError("spectra must be a numeric three-dimensional array.") from exc
        if not np.issubdtype(spectrum_cube.dtype, np.number) or np.issubdtype(
            spectrum_cube.dtype, np.complexfloating
        ):
            raise TypeError("spectra must be a real numeric three-dimensional array.")
        if spectrum_cube.ndim != 3 or spectrum_cube.shape[:2] != map_shape:
            raise ValueError(
                "spectra must have shape "
                f"({map_shape[0]}, {map_shape[1]}, n_spec); got {spectrum_cube.shape}."
            )
        if spectrum_cube.shape[2] == 0:
            raise ValueError("spectra must contain at least one spectral point.")
        if spectral_axis is None:
            raise ValueError("spectral_axis is required when spectra is supplied.")
        spectrum_axis = _as_axis(spectral_axis, "spectral_axis")
        if spectrum_axis.size != spectrum_cube.shape[2]:
            raise ValueError(
                f"spectral_axis must contain {spectrum_cube.shape[2]} values; got {spectrum_axis.size}."
            )
        if spectrum_axis.size > 1:
            differences = np.diff(spectrum_axis)
            if not (np.all(differences > 0) or np.all(differences < 0)):
                raise ValueError("spectral_axis must be strictly monotonic.")

    supplied_snapshots = (
        snapshot_data is not None,
        snapshot_flat is not None,
        snapshot_mux is not None,
    )
    detector_snapshots: dict[str, Any] | None = None
    resolved_snapshot_roi = _normalise_snapshot_roi(snapshot_roi)
    if resolved_snapshot_roi is not None and not all(supplied_snapshots):
        raise ValueError("snapshot_roi may only be supplied together with detector snapshots.")
    if any(supplied_snapshots) and not all(supplied_snapshots):
        raise ValueError(
            "snapshot_data, snapshot_flat, and snapshot_mux must be supplied together."
        )
    if all(supplied_snapshots):
        data_image = _as_snapshot(snapshot_data, "snapshot_data")
        flat_image = _as_snapshot(snapshot_flat, "snapshot_flat")
        mux_image = _as_snapshot(snapshot_mux, "snapshot_mux")
        if flat_image.shape != data_image.shape or mux_image.shape != data_image.shape:
            raise ValueError(
                "snapshot_data, snapshot_flat, and snapshot_mux must have the same shape; "
                f"got {data_image.shape}, {flat_image.shape}, and {mux_image.shape}."
            )
        data_frame = _snapshot_frame(snapshot_data_frame, "snapshot_data_frame", 0)
        flat_frame = _snapshot_frame(snapshot_flat_frame, "snapshot_flat_frame", 0)
        mux_frame = _snapshot_frame(snapshot_mux_frame, "snapshot_mux_frame", data_frame)
        detector_snapshots = {
            "shape": [int(data_image.shape[0]), int(data_image.shape[1])],
            "data": _pack_float32(data_image),
            "flat": _pack_float32(flat_image),
            "mux": _pack_float32(mux_image),
            "frames": {"data": data_frame, "flat": flat_frame, "mux": mux_frame},
            "labels": {
                "data": str(snapshot_data_label or "data detector image"),
                "flat": str(snapshot_flat_label or "flat detector image"),
                "mux": str(snapshot_mux_label or "log(mean flat / data); invalid pixels masked"),
            },
            "ranges": {
                "data": _snapshot_range(data_image),
                "flat": _snapshot_range(flat_image),
                "mux": _snapshot_range(mux_image),
            },
            "roi": resolved_snapshot_roi,
        }

    resolved_calibration_diagnostic = _normalise_calibration_diagnostic(
        calibration_diagnostic
    )
    resolved_roi_diagnostic = _normalise_roi_diagnostic(roi_diagnostic)

    resolved_labels = _normalise_text_mapping(labels, _DEFAULT_LABELS, "labels")
    if title is not None:
        resolved_labels["title"] = str(title)
    resolved_units = _normalise_text_mapping(units, _DEFAULT_UNITS, "units")
    resolved_metadata = _normalise_metadata(metadata)

    payload = {
        "schema": "dispersive-xas.mapping-report.v1",
        "shape": [map_shape[0], map_shape[1]],
        "equal_spatial_scale": bool(equal_spatial_scale),
        "x": [float(value) for value in x_axis],
        "y": [float(value) for value in y_axis],
        "maps": {
            "edge_jump": _pack_float32(jump),
            "edge_shift": _pack_float32(shift),
            **{
                name: None if array is None else _pack_float32(array)
                for name, array in optional_maps.items()
            },
        },
        "valid_mask": _pack_uint8(effective_valid),
        "spectra": None if spectrum_cube is None else _pack_float32(spectrum_cube),
        "spectral_axis": None if spectrum_axis is None else [float(value) for value in spectrum_axis],
        "calibration_diagnostic": resolved_calibration_diagnostic,
        "roi_diagnostic": resolved_roi_diagnostic,
        "detector_snapshots": detector_snapshots,
        "labels": resolved_labels,
        "units": resolved_units,
        "metadata": resolved_metadata,
        "ranges": {
            "edge_jump": _finite_range(jump, effective_valid),
            "edge_shift": _finite_range(shift, effective_valid, symmetric_abs=True),
        },
        "initial_selection": _initial_valid_point(effective_valid),
    }

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    cdn_url = _resolve_plotly_cdn(plotly_cdn)
    visible_title = html.escape(resolved_labels["title"])
    page = _REPORT_TEMPLATE
    replacements = {
        "__DOCUMENT_TITLE__": visible_title,
        "__VISIBLE_TITLE__": visible_title,
        "__PLOTLY_CDN__": html.escape(cdn_url, quote=True),
        "__EDGE_JUMP_CONTROL_TITLE__": html.escape(resolved_labels["edge_jump"]),
        "__EDGE_SHIFT_CONTROL_TITLE__": html.escape(resolved_labels["edge_shift"]),
        "__METADATA_SECTION__": _metadata_section(resolved_metadata),
        "__PAYLOAD_JSON__": _json_for_script(payload),
    }
    for marker, value in replacements.items():
        page = page.replace(marker, value)
    _atomic_write_text(destination, page)
    return destination


def _index_entries(
    reports: Mapping[str, str | os.PathLike[str]] | Sequence[Any],
    index_path: Path,
) -> list[dict[str, str]]:
    if isinstance(reports, Mapping):
        raw_entries: Sequence[Any] = [
            {"label": str(label), "href": path} for label, path in reports.items()
        ]
    elif isinstance(reports, Sequence) and not isinstance(reports, (str, bytes, os.PathLike)):
        raw_entries = reports
    else:
        raise TypeError("reports must be a mapping or a sequence of report entries.")

    entries: list[dict[str, str]] = []
    for item in raw_entries:
        description = ""
        if isinstance(item, Mapping):
            if "href" not in item and "path" not in item:
                raise ValueError("Each report mapping needs an 'href' or 'path'.")
            href_value = item.get("href", item.get("path"))
            label = str(item.get("label", Path(os.fspath(href_value)).stem))
            description = str(item.get("description", ""))
        elif isinstance(item, tuple) and len(item) in (2, 3):
            label = str(item[0])
            href_value = item[1]
            description = "" if len(item) == 2 else str(item[2])
        else:
            href_value = item
            label = Path(os.fspath(item)).stem

        raw_href = os.fspath(href_value)
        parsed_href = urlsplit(raw_href)
        windows_drive_path = (
            len(raw_href) >= 3
            and raw_href[0].isalpha()
            and raw_href[1] == ":"
            and raw_href[2] in {"/", "\\"}
        )
        if raw_href.startswith("//"):
            raise ValueError("Protocol-relative report URLs are not supported.")
        if parsed_href.scheme and not windows_drive_path:
            scheme = parsed_href.scheme.lower()
            if scheme not in {"http", "https", "file"}:
                raise ValueError(
                    f"Unsupported report URL scheme {scheme!r}; "
                    "expected http, https, or file."
                )
            href = raw_href
        elif raw_href.startswith("#"):
            href = raw_href
        else:
            report_path = Path(raw_href).expanduser()
            if report_path.is_absolute():
                relative = os.path.relpath(report_path, start=index_path.parent)
            else:
                relative = raw_href
            href = quote(relative.replace(os.sep, "/"), safe="/._-~")
        entries.append({"label": label, "href": href, "description": description})
    return entries


def write_mapping_index(
    output_path: str | os.PathLike[str],
    reports: Mapping[str, str | os.PathLike[str]] | Sequence[Any],
    *,
    title: str = "2D XAS Mapping Results",
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write a lightweight HTML index linking a collection of mapping reports.

    ``reports`` may be a ``{label: path}`` mapping, a sequence of paths,
    ``(label, path[, description])`` tuples, or mappings with ``label``,
    ``href``/``path``, and optional ``description`` keys.
    """
    destination = Path(output_path).expanduser()
    entries = _index_entries(reports, destination)
    resolved_metadata = _normalise_metadata(metadata)
    cards = []
    for entry in entries:
        description = (
            f'<p>{html.escape(entry["description"])}</p>' if entry["description"] else ""
        )
        cards.append(
            '<li class="report-card">'
            f'<a href="{html.escape(entry["href"], quote=True)}">{html.escape(entry["label"])}</a>'
            f"{description}</li>"
        )
    empty_message = '<p class="empty">No mapping reports are available.</p>' if not cards else ""
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(str(title))}</title>
  <style>
    body {{ margin: 0; color: #172033; background: #f6f8fb; font-family: Arial, sans-serif; }}
    main {{ width: min(1050px, 100%); margin: 0 auto; padding: 28px 20px; }}
    h1 {{ margin: 0 0 18px; font-size: clamp(23px, 3vw, 34px); }}
    ul {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; padding: 0; list-style: none; }}
    .report-card {{ padding: 16px; border: 1px solid #d7dde6; border-radius: 9px; background: #fff; }}
    .report-card a {{ color: #1769aa; font-weight: 700; text-decoration: none; }}
    .report-card a:hover {{ text-decoration: underline; }}
    .report-card p {{ margin: 8px 0 0; color: #5f6b7a; font-size: 13px; line-height: 1.45; }}
    .empty {{ color: #5f6b7a; }}
    .metadata {{ margin-top: 18px; }}
  </style>
</head>
<body>
  <main id="mapping-report-index" data-report-kind="dxas-2d-mapping-index">
    <h1>{html.escape(str(title))}</h1>
    {empty_message}
    <ul>{''.join(cards)}</ul>
    {_metadata_section(resolved_metadata)}
  </main>
</body>
</html>
"""
    _atomic_write_text(destination, page)
    return destination
