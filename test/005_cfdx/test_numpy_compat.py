import numpy as np
import pytest

from cape.cfdx.databook import FMDataBook
from cape.cfdx.lineload import CaseLL
from cape.dkit.rdb import trapz


@pytest.mark.parametrize("theta", [90.0, np.float64(90.0), np.float32(90.0)])
def test_transform_euler321(theta):
    fm = {
        "CA": np.array([1.0, 2.0]),
        "CY": np.array([0.0, 0.0]),
        "CN": np.array([3.0, 4.0]),
    }
    FMDataBook.TransformFM(fm, {"Type": "Euler321", "theta": theta})
    # Pitching by 90 degrees swaps axial and normal force
    assert np.allclose(fm["CA"], [-3.0, -4.0])
    assert np.allclose(fm["CY"], 0.0)
    assert np.allclose(fm["CN"], [1.0, 2.0])


def test_transform_scale():
    fm = {
        "CA": np.array([3.0]),
        "CLL": np.array([1.0]),
        "CLM": np.array([2.0]),
    }
    FMDataBook.TransformFM(fm, {"Type": "ScaleCoeffs", "CLL": -0.5})
    assert np.allclose(fm["CLL"], -0.5)
    assert np.allclose(fm["CLM"], 2.0)


# The sectional CLN is stored with the opposite sign of the integrated one
@pytest.mark.parametrize(
    "force, moment, sign", [("CN", "CLM", 1.0), ("CY", "CLN", -1.0)])
def test_correct_lineload(force, moment, sign):
    # Line load with zero force and moment
    ll = CaseLL.__new__(CaseLL)
    ll.x = np.linspace(0.0, 1.0, 101)
    setattr(ll, force, np.zeros(101))
    setattr(ll, moment, np.zeros(101))
    # Correct to target values
    func = getattr(ll, f"Correct{force}2")
    func(0.8, 0.3, np.ones(101), ll.x.copy(), xMRP=0.5)
    # Test integrated loads
    assert trapz(getattr(ll, force), ll.x) == pytest.approx(0.8)
    assert trapz(sign*getattr(ll, moment), ll.x) == pytest.approx(0.3)
