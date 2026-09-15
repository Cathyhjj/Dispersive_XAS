import base64
import json
from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import Dispersive_XAS as dxas  # noqa: E402
from Dispersive_XAS.web import write_mapping_index, write_mapping_report  # noqa: E402


TEST_CDN = "https://cdn.plot.ly/plotly-test.min.js"


def _tiny_mapping():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0])
    edge_jump = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    edge_shift = np.array([[-1.0, 0.0, 1.0], [-0.5, 0.5, 1.5]])
    spectral_axis = np.array([7100.0, 7101.0, 7102.0, 7103.0])
    spectra = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) / 10.0
    return x, y, edge_jump, edge_shift, spectral_axis, spectra


def _payload_from_html(page: str) -> dict:
    marker = '<script id="mapping-report-payload" type="application/json">'
    start = page.index(marker) + len(marker)
    end = page.index("</script>", start)
    return json.loads(page[start:end])


def _decode_float32(payload: dict) -> np.ndarray:
    values = np.frombuffer(base64.b64decode(payload["data"]), dtype="<f4")
    return values.reshape(payload["shape"])


def test_mapping_report_contains_linked_plot_controls_and_float32_cube(tmp_path):
    x, y, jump, shift, spectral_axis, spectra = _tiny_mapping()
    output = tmp_path / "mapping.html"
    snapshot_data = np.arange(12, dtype=np.float64).reshape(3, 4)
    snapshot_flat = snapshot_data + 20.0
    snapshot_mux = np.log(snapshot_flat / np.where(snapshot_data > 0, snapshot_data, np.nan))
    calibration_diagnostic = {
        "experimental_energy_eV": [6536.0, 6537.0, 6538.0, 6539.0],
        "experimental_normalized": [0.0, 0.2, 0.8, 1.0],
        "reference_energy_eV": [6535.5, 6536.5, 6537.5, 6538.5, 6539.5],
        "reference_normalized": [0.0, 0.05, 0.45, 0.95, 1.0],
        "declared_e0_eV": 6537.67,
        "experimental_label": "foil <unsafe>.hdf",
        "reference_label": "Mn reference <unsafe>",
        "metadata": {
            "status": "applied_provisional",
            "element": "Mn",
            "edge": "K",
            "slope_eV_per_pixel": 0.265,
            "intercept_eV": 6508.0,
            "derivative_correlation": 0.98,
            "feature_count": 4,
            "feature_rmse_eV": 0.4,
            "heldout_feature_rmse_eV": 1.2,
            "split_half": {"maximum_mapping_axis_difference_eV": 0.03},
            "quality_gate": {"decision": "apply_energy_axis"},
            "warnings": ["Element identity inferred."],
        },
    }
    roi_diagnostic = {
        "foil_flat_image": snapshot_flat,
        "mapping_flat_image": snapshot_flat + 3.0,
        "detector_columns": np.arange(4),
        "applied_top_rows": [0.2, 0.2, 0.3, 0.3],
        "applied_bottom_rows": [1.8, 1.8, 1.9, 1.9],
        "mapping_fit_top_rows": [0.1, 0.2, 0.2, 0.3],
        "mapping_fit_bottom_rows": [1.7, 1.8, 1.8, 1.9],
        "foil_spectrum_pixels": np.arange(4),
        "foil_spectrum_mu": [0.0, 0.2, 0.8, 1.0],
        "foil_flat_label": "foil flat.hdf",
        "mapping_flat_label": "mapping flat.hdf",
        "foil_label": "foil.hdf",
        "metadata": {
            "applied_roi": {
                "center_row_at_col0": 1.0,
                "slope_per_col": 0.03,
                "half_width": 0.8,
            },
            "foil_fit_to_mapping_fit_comparison": {
                "maximum_absolute_endpoint_shift_pixels": 0.2,
                "binary_mask_iou": 0.95,
            },
            "foil_flat_integrated_frame_cv": 0.002,
            "mapping_flat_integrated_frame_cv": 0.003,
            "foil_flat_to_mapping_flat_profile_correlation": 0.97,
        },
    }

    written = write_mapping_report(
        output,
        x,
        y,
        jump,
        shift,
        edge_position=shift + 7112.0,
        derivative_peak=jump * 2.0,
        valid_mask=np.array([[True, True, False], [True, True, True]]),
        frame_index=np.arange(6).reshape(2, 3),
        spectra=spectra,
        spectral_axis=spectral_axis,
        snapshot_data=snapshot_data,
        snapshot_flat=snapshot_flat,
        snapshot_mux=snapshot_mux,
        snapshot_data_frame=7,
        snapshot_flat_frame=2,
        snapshot_mux_frame=7,
        snapshot_data_label="sample.hdf",
        snapshot_flat_label="flat.hdf",
        snapshot_mux_label="log(mean of 10 accepted flat frames / data)",
        snapshot_roi={
            "center_row_at_col0": 1.0,
            "slope_per_col": 0.03,
            "half_width": 0.8,
            "label": "Applied ROI <unsafe>",
        },
        calibration_diagnostic=calibration_diagnostic,
        roi_diagnostic=roi_diagnostic,
        labels={"title": "Tiny mapping", "x": "Stage X", "y": "Stage Y"},
        units={"x": "mm", "y": "mm"},
        metadata={"sample": "demo <unsafe>", "scan": np.int64(42)},
        equal_spatial_scale=True,
        plotly_cdn=TEST_CDN,
    )

    assert written == output
    page = output.read_text(encoding="utf-8")
    assert f'<script src="{TEST_CDN}"></script>' in page
    assert 'id="mapping-report-plot"' in page
    assert 'data-report-kind="dxas-2d-mapping"' in page
    assert "Absorption edge jump" in page
    assert "Absorption edge shift" in page
    assert 'id="selected-point-info"' in page
    assert 'id="edge-jump-vmin"' in page
    assert 'id="edge-shift-vmax"' in page
    assert 'id="download-selected-spectrum"' in page
    assert 'id="compare-pixels"' in page
    assert 'id="clear-compared-pixels"' in page
    assert 'id="compare-pixels-status"' in page
    assert 'aria-pressed="false"' in page
    assert 'id="detector-snapshot-section"' in page
    assert 'id="detector-snapshot-plot"' in page
    assert "renderDetectorSnapshots" in page
    assert "const roi = detectorSnapshots.roi;" in page
    assert 'fillcolor: "rgba(34, 211, 238, 0.14)"' in page
    assert 'id="calibration-diagnostic-section"' in page
    assert 'id="roi-diagnostic-section"' in page
    assert "renderCalibrationDiagnostic" in page
    assert "renderRoiDiagnostic" in page
    assert 'autorange: "reversed"' in page
    assert page.index('<section id="calibration-diagnostic-section"') < page.index(
        '<section id="roi-diagnostic-section"'
    ) < page.index('<section id="detector-snapshot-section"')
    assert 'colorscale: "Magma"' in page
    assert "log(mean flat / data)" in page
    assert 'gd.on("plotly_click"' in page
    assert "Plotly.restyle" in page
    assert 'type: "text/csv;charset=utf-8"' in page
    assert "SIGNED_SHIFT_COLORSCALE" in page
    assert '"#1769aa"' in page
    assert '"#f3f4f6"' in page
    assert '"#d97706"' in page
    assert "RdBu" not in page
    assert "%{customdata:.6g}" in page
    assert "selected-edge-position-marker" in page
    assert "selected-edge-step-amplitude" in page
    assert "multiple supplied μ spectra" in page
    assert "multiple normalized μ spectra" not in page
    assert "before normalization" not in page
    assert "roiDiagnostic.image_value_label" in page
    assert "log1p(counts)" not in page
    assert "MAX_COMPARE_PIXELS = 6" in page
    assert "comparisonTraces" in page
    assert "renderSpectrumState" in page
    assert 'compareButton.textContent = compareMode ? "Finish comparing" : "Compare pixels"' in page
    assert "Comparison limit reached" in page
    assert "compareButton.disabled = spectra === null" in page
    assert 'relayout["shapes[0].x0"]' in page
    assert "demo <unsafe>" not in page
    assert "foil <unsafe>" not in page
    assert "Mn reference <unsafe>" not in page
    assert "Applied ROI <unsafe>" not in page
    assert "demo &lt;unsafe&gt;" in page

    payload = _payload_from_html(page)
    assert payload["schema"] == "dispersive-xas.mapping-report.v1"
    assert payload["shape"] == [2, 3]
    assert payload["equal_spatial_scale"] is True
    assert payload["spectra"]["encoding"] == "base64"
    assert payload["spectra"]["dtype"] == "<f4"
    assert payload["spectra"]["shape"] == [2, 3, 4]
    assert payload["maps"]["edge_position"] is not None
    assert payload["maps"]["derivative_peak"] is not None
    assert payload["maps"]["frame_index"] is not None
    assert payload["metadata"] == {"sample": "demo <unsafe>", "scan": 42}
    snapshots = payload["detector_snapshots"]
    calibration = payload["calibration_diagnostic"]
    assert calibration["declared_e0_eV"] == pytest.approx(6537.67)
    assert calibration["metadata"]["status"] == "applied_provisional"
    roi = payload["roi_diagnostic"]
    assert roi["shape"] == [3, 4]
    assert roi["image_value_label"] == "Displayed detector intensity"
    assert roi["image_value_unit"] == ""
    np.testing.assert_allclose(_decode_float32(roi["foil_flat_image"]), snapshot_flat)
    np.testing.assert_allclose(
        _decode_float32(roi["mapping_flat_image"]), snapshot_flat + 3.0
    )
    assert snapshots["shape"] == [3, 4]
    assert snapshots["frames"] == {"data": 7, "flat": 2, "mux": 7}
    assert snapshots["labels"] == {
        "data": "sample.hdf",
        "flat": "flat.hdf",
        "mux": "log(mean of 10 accepted flat frames / data)",
    }
    assert snapshots["roi"] == {
        "center_row_at_col0": pytest.approx(1.0),
        "slope_per_col": pytest.approx(0.03),
        "half_width": pytest.approx(0.8),
        "label": "Applied ROI <unsafe>",
    }
    np.testing.assert_allclose(_decode_float32(snapshots["data"]), snapshot_data)
    np.testing.assert_allclose(_decode_float32(snapshots["flat"]), snapshot_flat)
    np.testing.assert_allclose(
        _decode_float32(snapshots["mux"]), snapshot_mux.astype(np.float32), equal_nan=True
    )
    np.testing.assert_allclose(
        snapshots["ranges"]["data"], np.percentile(snapshot_data, [1.0, 99.0])
    )
    valid = np.array([[True, True, False], [True, True, True]])
    np.testing.assert_allclose(
        payload["ranges"]["edge_jump"],
        np.percentile(jump[valid], [2.0, 98.0]),
    )
    shift_bound = np.percentile(np.abs(shift[valid]), 98.0)
    np.testing.assert_allclose(payload["ranges"]["edge_shift"], [-shift_bound, shift_bound])

    decoded = np.frombuffer(base64.b64decode(payload["spectra"]["data"]), dtype="<f4")
    np.testing.assert_allclose(decoded.reshape(2, 3, 4), spectra.astype(np.float32))


def test_mapping_report_without_spectra_still_writes_two_maps(tmp_path):
    x, y, jump, shift, _spectral_axis, _spectra = _tiny_mapping()
    output = tmp_path / "maps_only.html"

    write_mapping_report(output, x, y, jump, shift, plotly_cdn=TEST_CDN)

    page = output.read_text(encoding="utf-8")
    payload = _payload_from_html(page)
    assert payload["spectra"] is None
    assert payload["spectral_axis"] is None
    assert payload["detector_snapshots"] is None
    assert payload["calibration_diagnostic"] is None
    assert payload["roi_diagnostic"] is None
    assert payload["initial_selection"] == [0, 1]
    assert payload["labels"]["spectral_axis"] == "Detector column"
    assert payload["labels"]["derivative"] == "dμ/d(detector column)"
    assert payload["units"]["spectral_axis"] == "detector pixel"
    assert payload["units"]["edge_position"] == "detector pixel"
    assert payload["units"]["edge_shift"] == "detector pixel"
    assert payload["units"]["derivative"] == "a.u./detector pixel"
    assert "Selected spectrum unavailable" in page


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"edge_jump": np.ones((3, 2))}, "edge_jump must have shape"),
        ({"valid_mask": np.ones((1, 3), dtype=bool)}, "valid_mask must have shape"),
        ({"spectra": np.ones((2, 2, 4)), "spectral_axis": np.arange(4)}, "spectra must have shape"),
        ({"spectra": np.ones((2, 3, 4))}, "spectral_axis is required"),
        (
            {"spectra": np.ones((2, 3, 4)), "spectral_axis": [1.0, 2.0, 2.0, 3.0]},
            "strictly monotonic",
        ),
        ({"spectral_axis": np.arange(4)}, "only be supplied together"),
        ({"snapshot_data": np.ones((3, 4))}, "must be supplied together"),
        (
            {
                "snapshot_data": np.ones((3, 4)),
                "snapshot_flat": np.ones((3, 5)),
                "snapshot_mux": np.ones((3, 4)),
            },
            "must have the same shape",
        ),
        (
            {
                "snapshot_data": np.ones((3, 4)),
                "snapshot_flat": np.ones((3, 4)),
                "snapshot_mux": np.ones((3, 4)),
                "snapshot_data_frame": -1,
            },
            "must be a non-negative integer",
        ),
        (
            {
                "snapshot_roi": {
                    "center_row_at_col0": 1.0,
                    "slope_per_col": 0.03,
                    "half_width": 0.8,
                }
            },
            "may only be supplied together",
        ),
        (
            {
                "snapshot_data": np.ones((3, 4)),
                "snapshot_flat": np.ones((3, 4)),
                "snapshot_mux": np.ones((3, 4)),
                "snapshot_roi": {
                    "center_row_at_col0": 1.0,
                    "slope_per_col": 0.03,
                    "half_width": 0.0,
                },
            },
            "half_width must be greater than zero",
        ),
    ],
)
def test_mapping_report_validates_shapes_and_spectral_contract(tmp_path, changes, match):
    x, y, jump, shift, _spectral_axis, _spectra = _tiny_mapping()
    arguments = {
        "output_path": tmp_path / "invalid.html",
        "x": x,
        "y": y,
        "edge_jump": jump,
        "edge_shift": shift,
        "plotly_cdn": TEST_CDN,
    }
    arguments.update(changes)

    with pytest.raises(ValueError, match=match):
        write_mapping_report(**arguments)


def test_mapping_index_writes_relative_escaped_report_links(tmp_path):
    report_one = tmp_path / "reports" / "report one.html"
    report_two = tmp_path / "reports" / "report-two.html"
    output = tmp_path / "index.html"

    written = write_mapping_index(
        output,
        [
            {"label": "Sample <one>", "path": report_one, "description": "First & best"},
            ("Sample two", report_two),
        ],
        metadata={"campaign": "2026-2-ChengyingHuang"},
    )

    assert written == output
    page = output.read_text(encoding="utf-8")
    assert 'data-report-kind="dxas-2d-mapping-index"' in page
    assert 'href="reports/report%20one.html"' in page
    assert 'href="reports/report-two.html"' in page
    assert "Sample &lt;one&gt;" in page
    assert "First &amp; best" in page
    assert "2026-2-ChengyingHuang" in page


def test_mapping_index_allows_safe_external_report_urls(tmp_path):
    output = tmp_path / "index.html"

    write_mapping_index(
        output,
        [
            ("HTTP", "http://example.test/report.html"),
            ("HTTPS", "https://example.test/report.html?scan=1&view=map"),
            ("Local file", "file:///tmp/report.html"),
        ],
    )

    page = output.read_text(encoding="utf-8")
    assert 'href="http://example.test/report.html"' in page
    assert 'href="https://example.test/report.html?scan=1&amp;view=map"' in page
    assert 'href="file:///tmp/report.html"' in page


@pytest.mark.parametrize(
    "href",
    [
        "javascript:alert(document.domain)",
        "javascript://example.test/%0Aalert(document.domain)",
        "data:text/html,<script>alert(1)</script>",
        "//example.test/report.html",
    ],
)
def test_mapping_index_rejects_unsafe_external_report_urls(tmp_path, href):
    with pytest.raises(ValueError, match="not supported|Unsupported report URL scheme"):
        write_mapping_index(tmp_path / "index.html", [("Unsafe", href)])


def test_mapping_writers_are_exported_from_public_namespaces():
    assert dxas.write_mapping_report is write_mapping_report
    assert dxas.write_mapping_index is write_mapping_index
