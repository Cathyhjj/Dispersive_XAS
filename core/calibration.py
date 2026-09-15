"""Pixel-to-energy calibration for DXAS."""

from __future__ import annotations

import csv
import math
from typing import Any, Optional, Sequence

import numpy as np

from .utils import date_today, time_now

__all__ = [
    "calibrate_regression",
    "fit_reference_spectrum_calibration",
    "EDXAS_Calibrate",
]


def _hann_smooth(values: np.ndarray, points: int) -> np.ndarray:
    """Smooth one finite spectrum with a normalized odd Hann window."""
    spectrum = np.asarray(values, dtype=float).reshape(-1)
    width = max(1, int(points))
    if width % 2 == 0:
        width += 1
    if width <= 1:
        return spectrum.copy()
    if width > spectrum.size:
        width = spectrum.size if spectrum.size % 2 else spectrum.size - 1
    if width <= 1:
        return spectrum.copy()
    window = np.hanning(width)
    window /= np.sum(window)
    pad = width // 2
    padded = np.pad(spectrum, pad, mode="edge")
    return np.convolve(padded, window, mode="valid")


def _linear_pre_post_normalize(
    axis: np.ndarray,
    values: np.ndarray,
    pre_window: Sequence[float],
    post_window: Sequence[float],
) -> np.ndarray:
    """Normalize a spectrum with independent linear pre/post baselines."""
    x = np.asarray(axis, dtype=float).reshape(-1)
    y = np.asarray(values, dtype=float).reshape(-1)
    if x.size != y.size:
        raise ValueError("axis and values must have equal length.")
    pre = (x >= float(pre_window[0])) & (x < float(pre_window[1]))
    post = (x >= float(post_window[0])) & (x < float(post_window[1]))
    if np.count_nonzero(pre) < 2 or np.count_nonzero(post) < 2:
        raise ValueError("Normalization windows must each contain at least two points.")
    pre_coefficient = np.polyfit(x[pre], y[pre], 1)
    post_coefficient = np.polyfit(x[post], y[post], 1)
    pre_line = np.polyval(pre_coefficient, x)
    denominator = np.polyval(post_coefficient, x) - pre_line
    finite_scale = np.abs(denominator[np.isfinite(denominator)])
    tolerance = max(float(np.nanmedian(finite_scale)) * 1e-9, 1e-12)
    if np.any(~np.isfinite(denominator)) or np.any(np.abs(denominator) <= tolerance):
        raise ValueError("Pre/post normalization produced a zero or non-finite edge step.")
    return (y - pre_line) / denominator


def _subpixel_peak(axis: np.ndarray, values: np.ndarray, mask: np.ndarray) -> tuple[int, float]:
    """Return the discrete maximum index and a local quadratic peak coordinate."""
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        raise ValueError("Peak-search window contains no points.")
    index = int(candidates[int(np.nanargmax(values[candidates]))])
    if index == 0 or index == len(axis) - 1:
        return index, float(axis[index])
    x = np.asarray(axis[index - 1 : index + 2], dtype=float)
    y = np.asarray(values[index - 1 : index + 2], dtype=float)
    try:
        coefficient = np.polyfit(x, y, 2)
    except (ValueError, np.linalg.LinAlgError):
        return index, float(axis[index])
    if not np.all(np.isfinite(coefficient)) or coefficient[0] >= 0:
        return index, float(axis[index])
    coordinate = float(-coefficient[1] / (2.0 * coefficient[0]))
    if coordinate < float(x[0]) or coordinate > float(x[-1]):
        coordinate = float(axis[index])
    return index, coordinate


def _positive_peaks(
    axis: np.ndarray,
    values: np.ndarray,
    window: Sequence[float],
    threshold: float,
    minimum_separation: float,
) -> list[int]:
    """Select separated local positive maxima, strongest first then axis ordered."""
    low, high = (float(value) for value in window)
    candidates = [
        int(index)
        for index in range(1, len(axis) - 1)
        if low <= float(axis[index]) <= high
        and values[index] > values[index - 1]
        and values[index] >= values[index + 1]
        and values[index] >= float(threshold)
    ]
    selected: list[int] = []
    for index in sorted(candidates, key=lambda item: values[item], reverse=True):
        if all(
            abs(float(axis[index]) - float(axis[other])) >= float(minimum_separation)
            for other in selected
        ):
            selected.append(index)
    return sorted(selected, key=lambda item: float(axis[item]))


def _polynomial_loocv_rmse(x: np.ndarray, y: np.ndarray, order: int) -> float:
    """Return leave-one-feature-out prediction RMSE, or infinity if underdetermined."""
    if len(x) <= order + 1:
        return math.inf
    errors: list[float] = []
    for index in range(len(x)):
        train_x = np.delete(x, index)
        train_y = np.delete(y, index)
        if len(train_x) < order + 1:
            return math.inf
        coefficient = np.polyfit(train_x, train_y, order)
        errors.append(float(np.polyval(coefficient, x[index]) - y[index]))
    return float(np.sqrt(np.mean(np.square(errors))))


def fit_reference_spectrum_calibration(
    experimental_spectrum: np.ndarray,
    reference_energy: np.ndarray,
    reference_spectrum: np.ndarray,
    *,
    experimental_pre_window: Sequence[float],
    experimental_post_window: Sequence[float],
    experimental_edge_window: Sequence[float],
    reference_edge_window: Sequence[float],
    comparison_energy_range: Sequence[float],
    slope_search: Sequence[float],
    experimental_feature_window: Sequence[float] | None = None,
    reference_feature_window: Sequence[float] | None = None,
    experimental_smoothing_points: int = 11,
    reference_smoothing_points: int = 9,
    derivative_loss_weight: float = 0.12,
    experimental_peak_threshold: float = 0.002,
    reference_peak_threshold: float = 0.002,
    experimental_peak_separation_pixels: float = 6.0,
    reference_peak_separation_eV: float = 2.0,
    feature_match_tolerance_pixels: float = 8.0,
    declared_reference_e0_eV: float | None = None,
) -> dict[str, Any]:
    """Fit a strictly increasing affine detector-pixel-to-energy calibration.

    The edge derivative maxima provide an anchor.  The dispersion is selected
    by a dense one-dimensional search that minimizes normalized-spectrum error
    plus a derivative-correlation penalty.  The experimental and reference
    spectra are independently normalized with linear pre/post-edge baselines,
    making the fit invariant to affine scale and offset.  Matched derivative
    landmarks provide model-conditioned cross-validation diagnostics; they are
    not independent held-out evidence.

    ``slope_search`` must contain positive values because this API supports only
    detector layouts whose energy increases with pixel number.  A best fit on
    either search boundary is returned for diagnosis but marked invalid so that
    callers can widen the search before applying the energy axis.

    The returned mapping stores coefficients in NumPy/polyfit order
    (highest-degree first) and includes all arrays needed for a diagnostic
    overlay.  Reference systematic uncertainty is deliberately not estimated.
    """
    experimental = np.asarray(experimental_spectrum, dtype=float).reshape(-1)
    ref_energy = np.asarray(reference_energy, dtype=float).reshape(-1)
    ref_values = np.asarray(reference_spectrum, dtype=float).reshape(-1)
    if experimental.size < 5:
        raise ValueError("experimental_spectrum must contain at least five points.")
    if ref_energy.size != ref_values.size or ref_energy.size < 5:
        raise ValueError("reference_energy and reference_spectrum must have equal length >= 5.")
    if not np.all(np.isfinite(experimental)):
        raise ValueError("experimental_spectrum must contain only finite values.")
    if not np.all(np.isfinite(ref_energy)) or not np.all(np.isfinite(ref_values)):
        raise ValueError("Reference arrays must contain only finite values.")
    if not np.all(np.diff(ref_energy) > 0):
        raise ValueError("reference_energy must be strictly increasing.")

    if len(comparison_energy_range) != 2:
        raise ValueError("comparison_energy_range must contain [minimum, maximum].")
    comparison_low, comparison_high = (
        float(value) for value in comparison_energy_range
    )
    if not (
        math.isfinite(comparison_low)
        and math.isfinite(comparison_high)
        and comparison_low < comparison_high
    ):
        raise ValueError("comparison_energy_range must be finite and ordered.")
    if len(reference_edge_window) != 2:
        raise ValueError("reference_edge_window must contain [minimum, maximum].")
    reference_edge_low, reference_edge_high = (
        float(value) for value in reference_edge_window
    )
    if not (
        math.isfinite(reference_edge_low)
        and math.isfinite(reference_edge_high)
        and reference_edge_low < reference_edge_high
    ):
        raise ValueError("reference_edge_window must be finite and ordered.")
    if len(slope_search) != 3:
        raise ValueError("slope_search must be [minimum, maximum, step] in eV/pixel.")
    slope_low, slope_high, slope_step = (float(value) for value in slope_search)
    if not (
        math.isfinite(slope_low)
        and math.isfinite(slope_high)
        and math.isfinite(slope_step)
        and 0 < slope_low <= slope_high
        and slope_step > 0
    ):
        raise ValueError(
            "slope_search must be positive and ordered, with finite values; "
            "only energy axes that increase with detector pixel are supported."
        )

    pixels = np.arange(experimental.size, dtype=float)
    experimental_smoothed = _hann_smooth(experimental, experimental_smoothing_points)
    experimental_normalized = _linear_pre_post_normalize(
        pixels,
        experimental_smoothed,
        experimental_pre_window,
        experimental_post_window,
    )
    reference_smoothed = _hann_smooth(ref_values, reference_smoothing_points)
    reference_overlap_low = max(comparison_low, float(ref_energy[0]))
    reference_overlap_high = min(comparison_high, float(ref_energy[-1]))
    reference_pre_window = (reference_overlap_low, reference_edge_low)
    reference_post_window = (
        reference_edge_high,
        float(np.nextafter(reference_overlap_high, math.inf)),
    )
    try:
        reference_normalized = _linear_pre_post_normalize(
            ref_energy,
            reference_smoothed,
            reference_pre_window,
            reference_post_window,
        )
    except ValueError as exc:
        raise ValueError(f"Reference normalization failed: {exc}") from exc
    experimental_derivative = np.gradient(experimental_normalized, pixels)
    reference_derivative = np.gradient(reference_normalized, ref_energy)

    exp_edge_mask = (
        (pixels >= float(experimental_edge_window[0]))
        & (pixels <= float(experimental_edge_window[1]))
    )
    ref_edge_mask = (
        (ref_energy >= reference_edge_low)
        & (ref_energy <= reference_edge_high)
    )
    exp_edge_index, experimental_edge_pixel = _subpixel_peak(
        pixels, experimental_derivative, exp_edge_mask
    )
    ref_edge_index, reference_derivative_edge_eV = _subpixel_peak(
        ref_energy, reference_derivative, ref_edge_mask
    )

    grid_tolerance = max(
        abs(slope_step) * 1e-9,
        np.finfo(float).eps * max(1.0, abs(slope_high)),
    )
    slopes = np.arange(slope_low, slope_high, slope_step, dtype=float)
    if slopes.size == 0 or slope_high - float(slopes[-1]) > grid_tolerance:
        slopes = np.append(slopes, slope_high)
    else:
        slopes[-1] = slope_high
    best: tuple[float, float, float, float, float] | None = None
    for slope in slopes:
        intercept = reference_derivative_edge_eV - slope * experimental_edge_pixel
        trial_energy = intercept + slope * pixels
        mask = (
            (trial_energy >= comparison_low)
            & (trial_energy <= comparison_high)
            & (trial_energy >= ref_energy[0])
            & (trial_energy <= ref_energy[-1])
        )
        if np.count_nonzero(mask) < 5:
            continue
        reference_interp = np.interp(trial_energy[mask], ref_energy, reference_normalized)
        derivative_interp = np.interp(trial_energy[mask], ref_energy, reference_derivative)
        spectrum_mse = float(
            np.mean(np.square(experimental_normalized[mask] - reference_interp))
        )
        experimental_d = experimental_derivative[mask] / slope
        experimental_d = (experimental_d - experimental_d.mean()) / (
            experimental_d.std() + 1e-12
        )
        reference_d = (derivative_interp - derivative_interp.mean()) / (
            derivative_interp.std() + 1e-12
        )
        derivative_correlation = float(np.mean(experimental_d * reference_d))
        loss = spectrum_mse + float(derivative_loss_weight) * (
            1.0 - derivative_correlation
        )
        candidate = (
            loss,
            float(slope),
            float(intercept),
            spectrum_mse,
            derivative_correlation,
        )
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise RuntimeError("Calibration slope search found no reference-overlap points.")

    slope_at_search_boundary = bool(
        np.isclose(best[1], slopes[0], rtol=0.0, atol=grid_tolerance)
        or np.isclose(best[1], slopes[-1], rtol=0.0, atol=grid_tolerance)
    )

    coefficient = np.asarray([best[1], best[2]], dtype=float)
    energy = np.polyval(coefficient, pixels)
    if not np.all(np.diff(energy) > 0):
        raise RuntimeError("The fitted calibration is not strictly increasing.")
    calibrated_reference = np.interp(energy, ref_energy, reference_normalized)
    comparison_mask = (
        (energy >= comparison_low)
        & (energy <= comparison_high)
        & (energy >= ref_energy[0])
        & (energy <= ref_energy[-1])
    )
    final_experimental_derivative = np.gradient(
        experimental_normalized, energy
    )[comparison_mask]
    final_reference_derivative = np.gradient(
        calibrated_reference, energy
    )[comparison_mask]
    derivative_correlation = float(
        np.corrcoef(final_experimental_derivative, final_reference_derivative)[0, 1]
    )

    if experimental_feature_window is None:
        experimental_feature_window = (
            max(0.0, (comparison_low - coefficient[1]) / coefficient[0]),
            min(float(pixels[-1]), (comparison_high - coefficient[1]) / coefficient[0]),
        )
    if reference_feature_window is None:
        reference_feature_window = (
            max(reference_edge_low, comparison_low),
            min(float(ref_energy[-1]), comparison_high),
        )

    experimental_peaks = _positive_peaks(
        pixels,
        experimental_derivative,
        experimental_feature_window,
        experimental_peak_threshold,
        experimental_peak_separation_pixels,
    )
    reference_peaks = _positive_peaks(
        ref_energy,
        reference_derivative,
        reference_feature_window,
        reference_peak_threshold,
        reference_peak_separation_eV,
    )
    pairs: list[tuple[int, int]] = []
    used_experimental: set[int] = set()
    for reference_index in sorted(
        reference_peaks,
        key=lambda index: reference_derivative[index],
        reverse=True,
    ):
        predicted_pixel = (
            float(ref_energy[reference_index]) - coefficient[1]
        ) / coefficient[0]
        nearby = [
            index
            for index in experimental_peaks
            if index not in used_experimental
            and abs(float(pixels[index]) - predicted_pixel)
            <= float(feature_match_tolerance_pixels)
        ]
        if nearby:
            experimental_index = min(
                nearby,
                key=lambda index: abs(float(pixels[index]) - predicted_pixel),
            )
            pairs.append((experimental_index, reference_index))
            used_experimental.add(experimental_index)
    pairs.sort(key=lambda pair: pixels[pair[0]])
    feature_pixels = np.asarray([pixels[pair[0]] for pair in pairs], dtype=float)
    feature_energies = np.asarray([ref_energy[pair[1]] for pair in pairs], dtype=float)
    predicted_features = (
        np.polyval(coefficient, feature_pixels) if feature_pixels.size else np.empty(0)
    )
    residuals = predicted_features - feature_energies
    feature_rmse_value = (
        float(np.sqrt(np.mean(np.square(residuals))))
        if residuals.size
        else math.inf
    )
    landmark_loocv_rmse_value = (
        _polynomial_loocv_rmse(feature_pixels, feature_energies, 1)
        if feature_pixels.size
        else math.inf
    )
    features = [
        {
            "experimental_pixel": float(pixels[experimental_index]),
            "reference_energy_eV": float(ref_energy[reference_index]),
            "predicted_energy_eV": float(energy[experimental_index]),
            "residual_eV": float(energy[experimental_index] - ref_energy[reference_index]),
        }
        for experimental_index, reference_index in pairs
    ]
    warnings: list[str] = []
    invalid_reasons: list[str] = []
    if len(features) < 5:
        warnings.append(
            f"Only {len(features)} derivative landmarks matched; absolute-energy validation is sparse."
        )
    if len(features) < 2:
        invalid_reasons.append(
            "Fewer than two derivative landmarks matched; calibration validation is insufficient."
        )
    if not math.isfinite(landmark_loocv_rmse_value):
        warnings.append("Landmark LOOCV RMSE is unavailable for the matched landmark count.")
    elif landmark_loocv_rmse_value > 1.0:
        warnings.append(
            f"Landmark LOOCV RMSE is {landmark_loocv_rmse_value:.3f} eV, above the 1 eV diagnostic threshold."
        )
    if not math.isfinite(derivative_correlation):
        invalid_reasons.append("Derivative correlation is non-finite.")
    elif derivative_correlation < 0.95:
        invalid_reasons.append(
            f"Derivative correlation is {derivative_correlation:.3f}, below the 0.95 diagnostic threshold."
        )
    if slope_at_search_boundary:
        invalid_reasons.append(
            "Best-fit slope lies on the slope_search boundary; widen slope_search before applying the calibration."
        )
    warnings.extend(invalid_reasons)

    valid = not invalid_reasons
    if not valid:
        status = "invalid_qc"
    elif warnings:
        status = "applied_with_qc_warning"
    else:
        status = "applied"

    metadata: dict[str, Any] = {
        "status": status,
        "valid": valid,
        "model": "strictly increasing affine edge-anchored full-spectrum overlay",
        "selected_order": 1,
        "coefficients": coefficient.tolist(),
        "coefficient_order": "descending",
        "unit": "eV",
        "slope_eV_per_pixel": float(coefficient[0]),
        "intercept_eV": float(coefficient[1]),
        "energy_min_eV": float(energy[0]),
        "energy_max_eV": float(energy[-1]),
        "strictly_monotonic": True,
        "dispersion_direction": "increasing",
        "experimental_derivative_max_pixel": experimental_edge_pixel,
        "reference_derivative_max_eV": reference_derivative_edge_eV,
        "spectrum_mse": float(best[3]),
        "derivative_correlation": derivative_correlation,
        "slope_at_search_boundary": slope_at_search_boundary,
        "feature_count": int(len(features)),
        "feature_rmse_eV": (
            feature_rmse_value if math.isfinite(feature_rmse_value) else None
        ),
        "landmark_loocv_rmse_eV": (
            landmark_loocv_rmse_value
            if math.isfinite(landmark_loocv_rmse_value)
            else None
        ),
        # Backward-compatible alias. These model-conditioned matches are not
        # independent held-out validation; new consumers should use the key above.
        "heldout_feature_rmse_eV": (
            landmark_loocv_rmse_value
            if math.isfinite(landmark_loocv_rmse_value)
            else None
        ),
        "experimental_feature_window_pixels": [
            float(experimental_feature_window[0]),
            float(experimental_feature_window[1]),
        ],
        "reference_feature_window_eV": [
            float(reference_feature_window[0]),
            float(reference_feature_window[1]),
        ],
        "comparison_energy_range_eV": [comparison_low, comparison_high],
        "reference_normalization": "independent linear pre/post-edge baselines",
        "reference_pre_window_eV": [
            float(reference_pre_window[0]),
            float(reference_pre_window[1]),
        ],
        "reference_post_window_eV": [
            float(reference_post_window[0]),
            float(reference_overlap_high),
        ],
        "landmark_validation": (
            "model-conditioned matched-peak LOOCV; not independent held-out validation"
        ),
        "reference_systematic_uncertainty_included": False,
        "warnings": warnings,
        "invalid_reasons": invalid_reasons,
        "features": features,
    }
    if declared_reference_e0_eV is not None:
        declared = float(declared_reference_e0_eV)
        metadata["declared_reference_e0_eV"] = declared
        metadata["pixel_at_declared_reference_e0"] = float(
            (declared - coefficient[1]) / coefficient[0]
        )
        metadata["energy_axis_convention"] = (
            "The measured reference energy axis is retained; the derivative maximum is not shifted "
            "to the reference file's declared E0."
        )

    return {
        "energy_axis_eV": energy,
        "experimental_pixel": pixels,
        "experimental_normalized": experimental_normalized,
        "reference_energy_eV": ref_energy,
        "reference_normalized": reference_normalized,
        "calibrated_reference": calibrated_reference,
        "metadata": metadata,
    }


def _plot_calibration(traces, title: str = "Calibration"):
    """Display calibration traces through the optional plotting adapter."""
    from ._display import show_lines

    show_lines(
        traces=traces,
        title=title,
        x_label="Energy (eV)",
        y_label="Absorption",
        show=True,
    )


def _fit_poly(train: np.ndarray, target: np.ndarray, order: int) -> np.ndarray:
    """Fit a polynomial mapping training pixel positions to target energies."""
    train = np.asarray(train, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    if train.size != target.size:
        raise ValueError("train and target must have equal length.")
    if train.size < order + 1:
        raise ValueError(
            f"Need at least {order + 1} points for polynomial order {order}, got {train.size}."
        )
    return np.polyfit(train, target, deg=int(order))


def calibrate_regression(
    train_spec: np.ndarray,
    target_standard: np.ndarray,
    peaks_train: np.ndarray,
    peaks_target: np.ndarray,
    order: int = 1,
    sample_spec: Optional[np.ndarray] = None,
    show: bool = True,
) -> np.ndarray:
    """Calibrate a pixel-space spectrum to energy space with polynomial fitting."""
    train_spec = np.asarray(train_spec, dtype=float)
    target_standard = np.asarray(target_standard, dtype=float)

    train_idx = np.asarray(peaks_train, dtype=int).reshape(-1)
    target_idx = np.asarray(peaks_target, dtype=int).reshape(-1)

    train_pts = train_spec[0][train_idx]
    target_pts = target_standard[0][target_idx]
    coef = _fit_poly(train_pts, target_pts, order=order)

    new_x = np.polyval(coef, train_spec[0])
    calibrated = np.array([new_x, train_spec[1]])

    print(f"Polynomial coefficients (highest degree first): {coef}")

    if sample_spec is not None:
        sample_spec = np.asarray(sample_spec, dtype=float)
        sample_new_x = np.polyval(coef, sample_spec[0])
        calibrated_sample = np.array([sample_new_x, sample_spec[1]])
        if show:
            _plot_calibration(
                [
                    {"x": calibrated[0], "y": calibrated[1], "name": "calibrated standard"},
                    {"x": target_standard[0], "y": target_standard[1], "name": "target standard"},
                    {"x": calibrated_sample[0], "y": calibrated_sample[1], "name": "calibrated sample"},
                ],
                title=f"Order-{order} calibration",
            )
        return calibrated, calibrated_sample

    if show:
        _plot_calibration(
            [
                {"x": calibrated[0], "y": calibrated[1], "name": "calibrated standard"},
                {"x": target_standard[0], "y": target_standard[1], "name": "target standard"},
            ],
            title=f"Order-{order} calibration",
        )
    return calibrated


class EDXAS_Calibrate:
    """Polynomial calibration mapping pixel positions to energy."""

    def __init__(
        self,
        train_spec: np.ndarray,
        target_spec: np.ndarray,
        train: np.ndarray,
        target: np.ndarray,
        order: int = 2,
        show: bool = True,
        save_param: bool = True,
        **param,
    ):
        """Fit and store a pixel-to-energy polynomial calibration.

        Parameters
        ----------
        train_spec:
            Experimental spectrum whose x-axis is still detector pixel index.
        target_spec:
            Reference spectrum on an energy axis.
        train, target:
            Matched feature positions in pixel and energy units.
        order:
            Polynomial order for the calibration curve.
        show:
            If ``True``, display diagnostic overlay plots.
        save_param:
            If ``True``, write calibration parameters to a dated text file.
        **param:
            Optional plotting style keywords forwarded to the display layer.
        """
        self.train_spec = np.asarray(train_spec, dtype=float)
        self.target_spec = np.asarray(target_spec, dtype=float)
        self.order = int(order)
        self.show = bool(show)

        self.train = np.asarray(train, dtype=float).reshape(-1)
        self.target = np.asarray(target, dtype=float).reshape(-1)
        self.coef = _fit_poly(self.train, self.target, order=self.order)

        predicted_train = np.polyval(self.coef, self.train)
        self.rmse = float(np.sqrt(np.mean((predicted_train - self.target) ** 2)))
        print(f"Calibration RMSE: {self.rmse:.6f} eV")

        energy = np.polyval(self.coef, self.train_spec[0])
        # Keep column 1 as calibrated energy for backward compatibility.
        self.new_x = np.column_stack((self.train_spec[0], energy))

        if self.show:
            _plot_calibration(
                [
                    {"x": self.new_x[:, 1], "y": self.train_spec[1], "name": "exp standard", "style": param},
                    {"x": self.target_spec[0], "y": self.target_spec[1], "name": "synchrotron spec", "style": param},
                ],
                title=f"Order-{self.order} calibration",
            )

        if save_param:
            self._write_params()

    def sample_spec(self, sample_spec: np.ndarray, **param) -> np.ndarray:
        """Apply the fitted calibration to a sample spectrum.

        Returns
        -------
        ndarray, shape (N, 2)
            Column 0 is the original pixel axis, column 1 is calibrated energy.
        """
        sample_spec = np.asarray(sample_spec, dtype=float)
        energy = np.polyval(self.coef, sample_spec[0])
        sample_new_x = np.column_stack((sample_spec[0], energy))
        if self.show:
            _plot_calibration(
                [{"x": sample_new_x[:, 1], "y": sample_spec[1], "name": "exp sample", "style": param}],
                title=f"Order-{self.order} calibrated sample",
            )
        return sample_new_x

    def _write_params(self) -> None:
        """Write calibration parameters to a text file."""
        filename = date_today() + "_fitting_parameters.txt"
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Fitting Parameters"])
            writer.writerow([f"Date: {date_today()}"])
            writer.writerow([f"Time: {time_now()}"])
            writer.writerow([f"Polynomial order: {self.order}"])
            writer.writerow([f"RMSE (eV): {self.rmse:.8f}"])
            writer.writerow(["Polynomial coefficients (highest degree first)"])
            writer.writerow(self.coef.tolist())
