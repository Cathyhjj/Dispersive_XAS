from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Dispersive_XAS.core.crystal import Bragg_Crystal, Crystal, Laue_Crystal  # noqa: E402


def _laue(R=-13.0):
    # The module's demo crystal: Si(111) at 24.5 keV, 3.8 m from the source.
    return Laue_Crystal(
        24.5, hkl=[1, 1, 1], surface_hkl=[1, 0, 0], p=3.8, divergence=4e-3, T=2e-4, R=R
    )


def test_laue_curvature_round_trips_through_its_energy_spread():
    # energy_spread_bent is divergence + footprint/R; the curvature that
    # explains a measured spread must give that spread back.  The old sign
    # returned R = +6.60 m, which gives 2021 eV for a 400 eV measurement.
    radius = _laue().curvature_calc(exp_spread=0.400)
    assert radius == pytest.approx(-6.60, abs=0.01)
    assert _laue(R=radius).energy_spread_bent == pytest.approx(0.400, rel=1e-9)


def test_bragg_curvature_round_trip_is_unchanged():
    radius = Bragg_Crystal(8, hkl=[1, 1, 1], p=1.2, divergence=1.2e-3, R=-2).curvature_calc(
        exp_spread=0.05
    )
    crystal = Bragg_Crystal(8, hkl=[1, 1, 1], p=1.2, divergence=1.2e-3, R=radius)
    assert crystal.energy_spread_bent_calc() == pytest.approx(0.05, rel=1e-9)


def test_laue_esrf_spread_uses_inverse_focus_and_computes_the_focus_itself():
    crystal = _laue()
    # Called before geometric_focus_calc(): it used to raise AttributeError.
    spread = crystal.energy_spread_bent_esrf
    f_g = crystal.f_g
    assert f_g == pytest.approx(crystal.geometric_focus_calc())
    theta = crystal.theta0
    expected = (
        crystal.beam_size / 1000 / np.cos(theta) / 2 * (1 / crystal.p - 1 / f_g)
        / np.tan(theta) * crystal.energy
    )
    assert spread == pytest.approx(expected)
    # 1/p - f_g (an inverse distance minus a distance) gave -23784 eV here.
    assert spread * 1000 == pytest.approx(388.9, abs=0.5)


def test_germanium_lattice_constant_matches_xraylib():
    crystal = Crystal(8, [1, 1, 1], crystal="Ge")
    assert crystal.lattice_cons == pytest.approx(5.65735, abs=1e-5)
    xraylib = pytest.importorskip("xraylib")
    assert crystal.lattice_cons == pytest.approx(xraylib.Crystal_GetCrystal("Ge")["a"], abs=1e-5)


def test_laue_detector_width_is_taken_normal_to_the_outgoing_ray():
    # Symmetric Si(111) Laue at 8.333 keV.  The exit width on a detector
    # normal to the outgoing ray is cos(theta) * footprint, scaled by
    # (f_g - d)/f_g; the former extra 1/cos(2 theta) made it 13 % wider.
    crystal = Laue_Crystal(
        8.333, hkl=[1, 1, 1], surface_hkl=[1, -1, 0], p=10.0, divergence=1e-3, R=2.0,
        condition="upper",
    )
    assert crystal.assy_angle == pytest.approx(0.0, abs=1e-12)
    f_g = crystal.geometric_focus_calc()
    distance = 0.5
    width = crystal.Laue_size_calc(distance)
    theta = crystal.theta0
    expected = (f_g - distance) / f_g * np.cos(theta) * crystal.foot_print / 1000
    assert width == pytest.approx(expected)
    assert 1 / np.cos(2 * theta) == pytest.approx(1.127, abs=0.001)
