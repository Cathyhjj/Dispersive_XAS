from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Dispersive_XAS.core.crystal import Laue_Crystal  # noqa: E402


def _laue(R=-13.0):
    # The module's demo crystal: Si(111) at 24.5 keV, 3.8 m from the source.
    return Laue_Crystal(
        24.5, hkl=[1, 1, 1], surface_hkl=[1, 0, 0], p=3.8, divergence=4e-3, T=2e-4, R=R
    )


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
