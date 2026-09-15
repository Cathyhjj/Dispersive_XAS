from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Dispersive_XAS.core.calibration import fit_reference_spectrum_calibration  # noqa: E402


def _reference_spectrum(energy: np.ndarray) -> np.ndarray:
    edge = 1.0 / (1.0 + np.exp(-(energy - 6538.0) / 0.7))
    features = (
        0.28 * np.exp(-0.5 * ((energy - 6548.5) / 1.1) ** 2)
        + 0.11 * np.exp(-0.5 * ((energy - 6563.0) / 1.4) ** 2)
        + 0.08 * np.exp(-0.5 * ((energy - 6579.0) / 1.8) ** 2)
    )
    return edge + features


def _synthetic_calibration_case():
    reference_energy = np.arange(6500.0, 6660.0, 0.2)
    reference = _reference_spectrum(reference_energy)
    pixels = np.arange(516, dtype=float)
    expected_slope = 0.265
    expected_intercept = 6508.2
    true_energy = expected_intercept + expected_slope * pixels
    experimental = np.interp(true_energy, reference_energy, reference)
    experimental = 0.23 + 1.31 * experimental + 0.00012 * pixels
    arguments = {
        "experimental_pre_window": (15, 70),
        "experimental_post_window": (320, 450),
        "experimental_edge_window": (95, 135),
        "reference_edge_window": (6532, 6544),
        "comparison_energy_range": (6520, 6610),
        "slope_search": (0.24, 0.29, 0.00025),
        "experimental_smoothing_points": 7,
        "reference_smoothing_points": 7,
        "experimental_peak_threshold": 0.001,
        "reference_peak_threshold": 0.001,
        "declared_reference_e0_eV": 6539.0,
    }
    return reference_energy, reference, pixels, true_energy, experimental, arguments


def test_reference_spectrum_calibration_recovers_monotonic_affine_axis():
    (
        reference_energy,
        reference,
        _pixels,
        true_energy,
        experimental,
        arguments,
    ) = _synthetic_calibration_case()

    result = fit_reference_spectrum_calibration(
        experimental,
        reference_energy,
        reference,
        **arguments,
    )

    metadata = result["metadata"]
    assert metadata["selected_order"] == 1
    assert metadata["strictly_monotonic"] is True
    assert metadata["unit"] == "eV"
    assert metadata["slope_eV_per_pixel"] == pytest.approx(0.265, abs=0.001)
    assert metadata["intercept_eV"] == pytest.approx(6508.2, abs=0.15)
    np.testing.assert_allclose(result["energy_axis_eV"], true_energy, rtol=0, atol=0.15)
    assert np.all(np.diff(result["energy_axis_eV"]) > 0)
    assert metadata["derivative_correlation"] > 0.97
    assert metadata["valid"] is True
    assert metadata["slope_at_search_boundary"] is False
    assert metadata["landmark_loocv_rmse_eV"] == metadata["heldout_feature_rmse_eV"]
    assert metadata["pixel_at_declared_reference_e0"] == pytest.approx(
        (6539.0 - metadata["intercept_eV"]) / metadata["slope_eV_per_pixel"]
    )


def test_reference_spectrum_calibration_is_invariant_to_reference_scale_and_offset():
    (
        reference_energy,
        reference,
        _pixels,
        _true_energy,
        experimental,
        arguments,
    ) = _synthetic_calibration_case()

    baseline = fit_reference_spectrum_calibration(
        experimental,
        reference_energy,
        reference,
        **arguments,
    )
    transformed = fit_reference_spectrum_calibration(
        experimental,
        reference_energy,
        17.5 + 6.25 * reference,
        **arguments,
    )

    np.testing.assert_allclose(
        transformed["reference_normalized"],
        baseline["reference_normalized"],
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        transformed["energy_axis_eV"],
        baseline["energy_axis_eV"],
        rtol=0,
        atol=1e-10,
    )
    assert transformed["metadata"]["valid"] is True


@pytest.mark.parametrize(
    "bad_reference_factory",
    [
        pytest.param(lambda energy: np.full_like(energy, 8.0), id="flat"),
        pytest.param(
            lambda energy: 8.0 + 0.003 * (energy - energy[0]),
            id="linear-baseline-only",
        ),
    ],
)
def test_reference_spectrum_calibration_rejects_featureless_reference(
    bad_reference_factory,
):
    (
        reference_energy,
        _reference,
        _pixels,
        _true_energy,
        experimental,
        arguments,
    ) = _synthetic_calibration_case()

    with pytest.raises(ValueError, match="Reference normalization failed.*zero"):
        fit_reference_spectrum_calibration(
            experimental,
            reference_energy,
            bad_reference_factory(reference_energy),
            **arguments,
        )


def test_reference_spectrum_calibration_marks_boundary_optimum_invalid():
    (
        reference_energy,
        reference,
        _pixels,
        _true_energy,
        experimental,
        arguments,
    ) = _synthetic_calibration_case()
    arguments["slope_search"] = (0.24, 0.25, 0.00025)

    result = fit_reference_spectrum_calibration(
        experimental,
        reference_energy,
        reference,
        **arguments,
    )

    metadata = result["metadata"]
    assert metadata["slope_eV_per_pixel"] == pytest.approx(0.25)
    assert metadata["slope_at_search_boundary"] is True
    assert metadata["valid"] is False
    assert metadata["status"] == "invalid_qc"
    assert any("slope_search boundary" in warning for warning in metadata["warnings"])


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {"reference_energy": np.r_[np.linspace(1.0, 2.0, 10), np.linspace(1.9, 5.0, 10)]},
            "strictly increasing",
        ),
        ({"slope_search": (0.3, 0.2, 0.01)}, "positive and ordered"),
        ({"experimental_pre_window": (1, 2)}, "at least two points"),
    ],
)
def test_reference_spectrum_calibration_validates_contract(changes, match):
    arguments = {
        "experimental_spectrum": np.linspace(0, 1, 20),
        "reference_energy": np.linspace(1, 5, 20),
        "reference_spectrum": np.linspace(0, 1, 20),
        "experimental_pre_window": (0, 4),
        "experimental_post_window": (15, 20),
        "experimental_edge_window": (5, 12),
        "reference_edge_window": (2, 4),
        "comparison_energy_range": (1, 5),
        "slope_search": (0.1, 0.3, 0.01),
    }
    arguments.update(changes)
    with pytest.raises(ValueError, match=match):
        fit_reference_spectrum_calibration(**arguments)
