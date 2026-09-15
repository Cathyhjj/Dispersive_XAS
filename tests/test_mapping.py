from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import Dispersive_XAS as dxas
from Dispersive_XAS.core.mapping import (
    EdgeMetrics,
    centers_to_edges,
    compute_edge_metrics,
    reshape_scan_values,
)


def _logistic(axis, center, amplitude=1.0, width=0.7):
    return amplitude / (1.0 + np.exp(-(np.asarray(axis) - center) / width))


def test_positive_edge_metrics_use_axis_and_default_median_reference():
    axis = 6400.0 + 0.5 * np.arange(120)
    centers = axis[[42, 50, 58]]
    amplitudes = np.array([1.5, 2.0, 2.5])
    spectra = np.stack(
        [_logistic(axis, center, amplitude) for center, amplitude in zip(centers, amplitudes)]
    )

    result = compute_edge_metrics(
        spectra,
        pre_edge_window=(0, 20),
        post_edge_window=(90, 115),
        edge_search_window=(30, 70),
        spectral_axis=axis,
    )

    assert isinstance(result, EdgeMetrics)
    np.testing.assert_array_equal(result.valid_mask, [True, True, True])
    np.testing.assert_allclose(result.edge_jump, amplitudes, atol=1e-8)
    np.testing.assert_allclose(result.edge_position, centers)
    assert result.reference_edge == centers[1]
    np.testing.assert_allclose(result.edge_shift, centers - centers[1])
    assert np.all(result.derivative_peak > 0)


def test_negative_and_absolute_derivative_polarities_keep_signed_peak():
    pixels = np.arange(80, dtype=float)
    falling = -_logistic(pixels, 35.0, amplitude=3.0)

    negative = compute_edge_metrics(
        falling,
        (0, 15),
        (60, 80),
        (25, 45),
        derivative_polarity="negative",
        reference_edge=30.0,
    )
    absolute = compute_edge_metrics(
        falling,
        (0, 15),
        (60, 80),
        (25, 45),
        derivative_polarity="absolute",
        reference_edge=30.0,
    )

    assert bool(negative.valid_mask)
    assert bool(absolute.valid_mask)
    assert negative.edge_jump == pytest.approx(-3.0, abs=1e-8)
    assert negative.edge_position == pytest.approx(35.0)
    assert negative.edge_shift == pytest.approx(5.0)
    assert negative.derivative_peak < 0
    assert absolute.derivative_peak < 0
    assert absolute.edge_position == negative.edge_position


def test_search_window_is_half_open_and_excludes_stronger_feature():
    pixels = np.arange(100, dtype=float)
    spectrum = _logistic(pixels, 30.0, amplitude=1.0)
    spectrum += _logistic(pixels, 70.0, amplitude=5.0)

    result = compute_edge_metrics(
        spectrum,
        (0, 10),
        (85, 100),
        (20, 50),
        reference_edge=30.0,
    )

    assert bool(result.valid_mask)
    assert result.edge_position == pytest.approx(30.0)


def test_edge_metrics_preserve_arbitrary_leading_shape():
    pixels = np.arange(70, dtype=float)
    centers = np.array([[25.0, 30.0], [35.0, 40.0]])
    spectra = np.stack(
        [_logistic(pixels, center) for center in centers.ravel()]
    ).reshape(2, 2, pixels.size)

    result = compute_edge_metrics(
        spectra,
        (0, 10),
        (55, 70),
        (15, 50),
    )

    assert result.edge_jump.shape == (2, 2)
    assert result.edge_position.shape == (2, 2)
    assert result.valid_mask.shape == (2, 2)
    np.testing.assert_allclose(result.edge_position, centers)


def test_nan_rows_are_tolerated_but_unmeasurable_edges_are_invalid():
    pixels = np.arange(80, dtype=float)
    usable = _logistic(pixels, 40.0, amplitude=2.0)
    usable[[2, 10, 39, 55, 72]] = np.nan
    all_nan = np.full_like(usable, np.nan)
    no_pre_edge = _logistic(pixels, 45.0, amplitude=1.0)
    no_pre_edge[:15] = np.nan
    constant = np.ones_like(usable)

    result = compute_edge_metrics(
        np.stack([usable, all_nan, no_pre_edge, constant]),
        (0, 15),
        (65, 80),
        (25, 55),
    )

    np.testing.assert_array_equal(result.valid_mask, [True, False, False, False])
    assert result.edge_jump[0] == pytest.approx(2.0, abs=1e-7)
    assert np.isnan(result.edge_jump[1])
    assert np.isnan(result.edge_jump[2])
    assert result.edge_jump[3] == pytest.approx(0.0)
    assert result.reference_edge == result.edge_position[0]
    assert result.edge_shift[0] == pytest.approx(0.0)
    assert np.all(np.isnan(result.edge_position[1:]))


def test_nonisolated_missing_runs_in_metric_windows_are_invalid():
    pixels = np.arange(80, dtype=float)
    base = _logistic(pixels, 40.0, amplitude=2.0)
    pre_gap = base.copy()
    pre_gap[3:8] = np.nan
    search_gap = base.copy()
    search_gap[34:47] = np.nan
    post_gap = base.copy()
    post_gap[68:74] = np.nan
    outside_gap = base.copy()
    outside_gap[16:22] = np.nan

    result = compute_edge_metrics(
        np.stack([pre_gap, search_gap, post_gap, outside_gap]),
        (0, 15),
        (65, 80),
        (25, 55),
    )

    np.testing.assert_array_equal(result.valid_mask, [False, False, False, True])
    assert np.all(np.isfinite(result.edge_jump))
    assert np.all(np.isnan(result.edge_position[:3]))
    assert result.edge_position[3] == pytest.approx(40.0)


def test_no_valid_edge_returns_nan_reference_and_shifts():
    result = compute_edge_metrics(
        np.ones((2, 30)),
        (0, 5),
        (25, 30),
        (10, 20),
    )

    assert not np.any(result.valid_mask)
    assert np.isnan(result.reference_edge)
    assert np.all(np.isnan(result.edge_shift))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"pre_edge_window": (5, 5)}, "pre_edge_window"),
        ({"edge_search_window": (0, 81)}, "edge_search_window"),
        ({"derivative_polarity": "sideways"}, "derivative_polarity"),
        ({"spectral_axis": np.r_[np.arange(79), 78]}, "strictly monotonic"),
        ({"reference_edge": np.nan}, "reference_edge"),
    ],
)
def test_edge_metric_validation(kwargs, message):
    options = {
        "pre_edge_window": (0, 10),
        "post_edge_window": (60, 80),
        "edge_search_window": (20, 60),
    }
    options.update(kwargs)

    with pytest.raises(ValueError, match=message):
        compute_edge_metrics(np.arange(80, dtype=float), **options)


def test_reshape_scan_values_horizontal_pads_scalar_map_with_nan():
    result = reshape_scan_values(np.arange(5), shape=(2, 3), fast_axis="horizontal")

    expected = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, np.nan]])
    np.testing.assert_allclose(result, expected, equal_nan=True)


def test_reshape_scan_values_vertical_preserves_profile_tail_and_truncates():
    profiles = np.arange(7 * 2, dtype=float).reshape(7, 2)

    result = reshape_scan_values(profiles, shape=(2, 3), fast_axis="vertical")

    assert result.shape == (2, 3, 2)
    np.testing.assert_array_equal(result[:, 0], profiles[0:2])
    np.testing.assert_array_equal(result[:, 1], profiles[2:4])
    np.testing.assert_array_equal(result[:, 2], profiles[4:6])


def test_reshape_scan_values_rejects_invalid_shape_and_axis():
    with pytest.raises(ValueError, match="shape"):
        reshape_scan_values(np.arange(3), shape=(0, 3))
    with pytest.raises(ValueError, match="fast_axis"):
        reshape_scan_values(np.arange(3), shape=(1, 3), fast_axis="diagonal")


def test_centers_to_edges_handles_nonuniform_descending_and_single_axes():
    np.testing.assert_allclose(
        centers_to_edges([0.0, 2.0, 5.0]),
        [-1.0, 1.0, 3.5, 6.5],
    )
    np.testing.assert_allclose(
        centers_to_edges([5.0, 2.0, 0.0]),
        [6.5, 3.5, 1.0, -1.0],
    )
    np.testing.assert_allclose(centers_to_edges([4.0]), [3.5, 4.5])


def test_centers_to_edges_rejects_nonmonotonic_or_nonfinite_axes():
    with pytest.raises(ValueError, match="strictly monotonic"):
        centers_to_edges([0.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        centers_to_edges([0.0, np.nan])


def test_mapping_api_is_exported_from_core_and_top_level():
    assert dxas.EdgeMetrics is EdgeMetrics
    assert dxas.compute_edge_metrics is compute_edge_metrics
    assert dxas.reshape_scan_values is reshape_scan_values
    assert dxas.centers_to_edges is centers_to_edges
    assert dxas.core.EdgeMetrics is EdgeMetrics
