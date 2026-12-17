import numpy as np
import pytest

from d2k_loop.data.sdc import ir_correct, overpotential_at, tafel_slope
from d2k_loop.schema import LSVCurve


def tafel_curve(eta_mV=350.0, b_mV=50.0, n=241):
    e = np.linspace(1.25, 1.85, n)
    j = 10.0 * 10 ** ((e - 1.23 - eta_mV / 1000) / (b_mV / 1000))
    return LSVCurve(potential_V_RHE=list(e), current_mA_cm2=list(j), ir_corrected=True)


def test_overpotential_recovers_known_value():
    assert overpotential_at(tafel_curve(eta_mV=350.0)) == pytest.approx(350.0, abs=1.0)


def test_overpotential_none_when_target_not_reached():
    c = tafel_curve()
    c.current_mA_cm2 = [min(x, 5.0) for x in c.current_mA_cm2]  # plateaus below 10
    assert overpotential_at(c) is None


def test_tafel_slope_recovers_known_value():
    assert tafel_slope(tafel_curve(b_mV=55.0)) == pytest.approx(55.0, rel=0.01)


def test_ir_correction_lowers_potential():
    c = tafel_curve()
    c.ir_corrected = False
    c.resistance_ohm, c.contact_area_cm2 = 20.0, 0.03
    corrected = ir_correct(c)
    assert corrected.ir_corrected
    assert corrected.potential_V_RHE[-1] < c.potential_V_RHE[-1]


def test_ir_correction_requires_resistance():
    c = tafel_curve()
    c.ir_corrected = False
    with pytest.raises(ValueError):
        ir_correct(c)
