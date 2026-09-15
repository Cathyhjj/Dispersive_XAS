"""Pure numerical helpers for spatially resolved DXAS mapping.

The functions in this module deliberately avoid HDF5, plotting, and GUI
dependencies.  They operate on already-extracted spectra and scan values, so
the same edge metrics can be reused by command-line, notebook, and web report
workflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "EdgeMetrics",
    "centers_to_edges",
    "compute_edge_metrics",
    "reshape_scan_values",
]


@dataclass(frozen=True)
class EdgeMetrics:
    """Per-spectrum absorption-edge measurements.

    All array fields have the leading shape of the input spectra (that is,
    the input shape with the final spectral dimension removed).

    ``edge_position`` and ``edge_shift`` use the units of ``spectral_axis``.
    When no axis is supplied, those values are detector-pixel coordinates.
    ``derivative_peak`` retains the signed derivative at the selected edge,
    including when ``derivative_polarity='absolute'``.
    """

    edge_jump: np.ndarray
    edge_position: np.ndarray
    edge_shift: np.ndarray
    derivative_peak: np.ndarray
    valid_mask: np.ndarray
    reference_edge: float

    @property
    def valid(self) -> np.ndarray:
        """Backward-friendly alias for :attr:`valid_mask`."""

        return self.valid_mask


def _validate_index_window(
    window: Sequence[int],
    spectral_points: int,
    name: str,
) -> tuple[int, int]:
    """Validate and normalize one half-open spectral-index window."""

    if window is None or len(window) != 2:
        raise ValueError(f"{name} must be a two-value half-open index window")
    start, stop = (int(window[0]), int(window[1]))
    if not (0 <= start < stop <= int(spectral_points)):
        raise ValueError(
            f"{name}={tuple(window)!r} is outside a spectrum with "
            f"{spectral_points} points; expected 0 <= start < stop <= {spectral_points}"
        )
    return start, stop


def _finite_mean(values: np.ndarray) -> np.ndarray:
    """Mean over the final axis without all-NaN runtime warnings."""

    finite = np.isfinite(values)
    counts = finite.sum(axis=-1)
    sums = np.where(finite, values, 0.0).sum(axis=-1, dtype=np.float64)
    result = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def _isolated_missing_mask(finite: np.ndarray) -> np.ndarray:
    """Mark nonfinite samples bounded by finite samples on both sides."""

    isolated = np.zeros(finite.shape, dtype=bool)
    if finite.shape[1] >= 3:
        isolated[:, 1:-1] = (
            ~finite[:, 1:-1] & finite[:, :-2] & finite[:, 2:]
        )
    return isolated


def _gradient_with_nan_interpolation(
    spectra: np.ndarray,
    spectral_axis: np.ndarray,
) -> np.ndarray:
    """Differentiate rows after filling only isolated nonfinite samples."""

    derivatives = np.full(spectra.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(spectra)

    complete = np.all(finite, axis=1)
    if np.any(complete):
        derivatives[complete] = np.gradient(
            spectra[complete], spectral_axis, axis=1
        )

    # The normal mapping path is fully finite and stays vectorized.  Handling
    # partial rows separately keeps isolated invalid detector values from
    # poisoning the entire derivative while avoiding a Python loop for clean
    # data.
    isolated_missing = _isolated_missing_mask(finite)
    partial_indices = np.flatnonzero(~complete & (finite.sum(axis=1) >= 2))
    ascending = bool(spectral_axis[-1] > spectral_axis[0])
    for row_index in partial_indices:
        row = spectra[row_index]
        keep = finite[row_index]
        if ascending:
            interpolated = np.interp(
                spectral_axis,
                spectral_axis[keep],
                row[keep],
            )
        else:
            interpolated = np.interp(
                spectral_axis[::-1],
                spectral_axis[keep][::-1],
                row[keep][::-1],
            )[::-1]
        filled = row.copy()
        fill = isolated_missing[row_index]
        filled[fill] = interpolated[fill]
        derivatives[row_index] = np.gradient(filled, spectral_axis)

    return derivatives


def compute_edge_metrics(
    spectra: np.ndarray,
    pre_edge_window: Sequence[int],
    post_edge_window: Sequence[int],
    edge_search_window: Sequence[int],
    *,
    spectral_axis: np.ndarray | None = None,
    derivative_polarity: str = "positive",
    reference_edge: float | None = None,
) -> EdgeMetrics:
    """Compute absorption-edge metrics over ``(..., spectral_points)`` data.

    Parameters
    ----------
    spectra
        One spectrum or an arbitrary leading stack of spectra.  The final
        dimension is always interpreted as the spectral dimension.
    pre_edge_window, post_edge_window, edge_search_window
        Half-open detector-index windows ``(start, stop)``.  These remain index
        windows even when a physical ``spectral_axis`` is supplied.
    spectral_axis
        Optional one-dimensional pixel or energy coordinate.  Defaults to
        ``np.arange(spectral_points)``.  It must be finite and strictly
        monotonic, but may be either increasing or decreasing.
    derivative_polarity
        ``"positive"`` selects the largest positive derivative, ``"negative"``
        selects the most negative derivative, and ``"absolute"`` selects the
        largest derivative magnitude.
    reference_edge
        Coordinate subtracted from every valid edge position.  When omitted,
        the median valid edge position is used.  If no valid edge exists, the
        returned reference and all shifts are NaN.

    Returns
    -------
    EdgeMetrics
        ``edge_jump`` is exactly ``mean(post) - mean(pre)`` using finite values.
        Edge positions are discrete coordinates at the selected derivative
        sample. Isolated nonfinite spectral samples bounded by finite neighbours
        are linearly interpolated; non-isolated gaps in any metric window make
        that spectrum invalid. ``valid_mask`` marks spectra for which all edge
        metrics are usable; independently computable edge jumps remain available
        even when an edge position is invalid.
    """

    values = np.asarray(spectra, dtype=np.float64)
    if values.ndim < 1:
        raise ValueError("spectra must have at least one dimension")
    spectral_points = int(values.shape[-1])
    if spectral_points < 2:
        raise ValueError("spectra must contain at least two spectral points")

    pre_start, pre_stop = _validate_index_window(
        pre_edge_window, spectral_points, "pre_edge_window"
    )
    post_start, post_stop = _validate_index_window(
        post_edge_window, spectral_points, "post_edge_window"
    )
    search_start, search_stop = _validate_index_window(
        edge_search_window, spectral_points, "edge_search_window"
    )

    if spectral_axis is None:
        axis = np.arange(spectral_points, dtype=np.float64)
    else:
        axis = np.asarray(spectral_axis, dtype=np.float64)
        if axis.ndim != 1 or axis.size != spectral_points:
            raise ValueError(
                "spectral_axis must be one-dimensional with one coordinate "
                f"per spectral point ({spectral_points})"
            )
        if not np.all(np.isfinite(axis)):
            raise ValueError("spectral_axis must contain only finite values")
        differences = np.diff(axis)
        if not (np.all(differences > 0) or np.all(differences < 0)):
            raise ValueError("spectral_axis must be strictly monotonic")

    polarity = str(derivative_polarity).strip().lower()
    if polarity not in {"positive", "negative", "absolute"}:
        raise ValueError(
            "derivative_polarity must be 'positive', 'negative', or 'absolute'"
        )

    leading_shape = values.shape[:-1]
    flat = values.reshape((-1, spectral_points))
    finite_samples = np.isfinite(flat)
    isolated_missing = _isolated_missing_mask(finite_samples)
    supported_samples = finite_samples | isolated_missing

    # Missing values are interpolable only when they are isolated and bounded
    # by observed neighbours.  A non-isolated gap in any metric window makes
    # the combined edge result invalid, although an independently computable
    # finite edge jump is still retained below.
    pre_supported = np.all(supported_samples[:, pre_start:pre_stop], axis=1)
    post_supported = np.all(supported_samples[:, post_start:post_stop], axis=1)
    search_supported = np.all(
        supported_samples[:, search_start:search_stop], axis=1
    )

    pre_mean = _finite_mean(flat[:, pre_start:pre_stop])
    post_mean = _finite_mean(flat[:, post_start:post_stop])
    edge_jump_flat = post_mean - pre_mean

    derivatives = _gradient_with_nan_interpolation(flat, axis)
    derivative_search = derivatives[:, search_start:search_stop]
    if polarity == "positive":
        scores = derivative_search
    elif polarity == "negative":
        scores = -derivative_search
    else:
        scores = np.abs(derivative_search)

    finite_scores = np.isfinite(scores)
    score_work = np.where(finite_scores, scores, -np.inf)
    local_indices = np.argmax(score_work, axis=1)
    rows = np.arange(flat.shape[0])
    peak_flat = derivative_search[rows, local_indices]
    edge_indices = search_start + local_indices
    position_flat = axis[edge_indices].astype(np.float64, copy=True)

    # Interpolation is permitted for isolated NaNs, but a search interval must
    # still contain at least two observed values to count as a measured edge.
    observed_search_points = finite_samples[:, search_start:search_stop].sum(axis=1)
    valid_flat = (
        np.isfinite(edge_jump_flat)
        & pre_supported
        & post_supported
        & search_supported
        & np.any(finite_scores, axis=1)
        & (observed_search_points >= 2)
        & np.isfinite(peak_flat)
    )
    if polarity == "positive":
        valid_flat &= peak_flat > 0
    elif polarity == "negative":
        valid_flat &= peak_flat < 0
    else:
        valid_flat &= np.abs(peak_flat) > 0

    position_flat[~valid_flat] = np.nan
    peak_flat[~valid_flat] = np.nan

    if reference_edge is None:
        valid_positions = position_flat[valid_flat]
        reference = (
            float(np.median(valid_positions))
            if valid_positions.size
            else float("nan")
        )
    else:
        reference_array = np.asarray(reference_edge, dtype=np.float64)
        if reference_array.ndim != 0 or not np.isfinite(reference_array):
            raise ValueError("reference_edge must be one finite scalar")
        reference = float(reference_array)

    shift_flat = np.full(position_flat.shape, np.nan, dtype=np.float64)
    if np.isfinite(reference):
        shift_flat[valid_flat] = position_flat[valid_flat] - reference

    return EdgeMetrics(
        edge_jump=edge_jump_flat.reshape(leading_shape),
        edge_position=position_flat.reshape(leading_shape),
        edge_shift=shift_flat.reshape(leading_shape),
        derivative_peak=peak_flat.reshape(leading_shape),
        valid_mask=valid_flat.reshape(leading_shape),
        reference_edge=reference,
    )


def reshape_scan_values(
    values: np.ndarray,
    shape: Sequence[int],
    fast_axis: str = "horizontal",
) -> np.ndarray:
    """Reshape sequential scan values into ``(rows, cols, *value_tail)``.

    The first input dimension is the acquired-frame dimension.  Missing frames
    are padded with NaN and extra frames are truncated.  A one-dimensional
    input therefore produces a scalar map, while inputs such as
    ``(frames, spectral_points)`` retain their profile tail.
    """

    if shape is None or len(shape) != 2:
        raise ValueError("shape must be a two-value (rows, columns) sequence")
    rows, cols = (int(shape[0]), int(shape[1]))
    if rows <= 0 or cols <= 0:
        raise ValueError("shape rows and columns must both be positive")

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 1:
        raise ValueError("values must have an acquired-frame dimension")

    expected = rows * cols
    tail_shape = array.shape[1:]
    padded = np.full((expected, *tail_shape), np.nan, dtype=np.float64)
    copy_count = min(expected, int(array.shape[0]))
    if copy_count:
        padded[:copy_count] = array[:copy_count]

    mode = str(fast_axis).strip().lower()
    if mode in {"horizontal", "x", "column", "columns", "col", "cols"}:
        return padded.reshape((rows, cols, *tail_shape))
    if mode in {"vertical", "y", "row", "rows"}:
        return padded.reshape((cols, rows, *tail_shape)).swapaxes(0, 1)
    raise ValueError(
        "fast_axis must be 'horizontal'/'x' or 'vertical'/'y'"
    )


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """Convert strictly monotonic bin centers to enclosing bin edges."""

    coordinates = np.asarray(centers, dtype=np.float64)
    if coordinates.ndim != 1 or coordinates.size == 0:
        raise ValueError("centers must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("centers must contain only finite values")
    if coordinates.size == 1:
        return np.array(
            [coordinates[0] - 0.5, coordinates[0] + 0.5],
            dtype=np.float64,
        )

    differences = np.diff(coordinates)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError("centers must be strictly monotonic")

    edges = np.empty(coordinates.size + 1, dtype=np.float64)
    edges[1:-1] = coordinates[:-1] + differences / 2.0
    edges[0] = coordinates[0] - differences[0] / 2.0
    edges[-1] = coordinates[-1] + differences[-1] / 2.0
    return edges
