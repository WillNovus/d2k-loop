"""Scanning-droplet-cell (SDC) voltammogram analysis.

Turns a raw LSV curve into the activity metrics HTE papers report:
overpotential at a target current density (usually 10 mA/cm^2) and the
Tafel slope.
"""

from __future__ import annotations

import numpy as np

from d2k_loop.schema import LSVCurve

E_EQ_OER_V = 1.23  # equilibrium potential of OER vs RHE


def ir_correct(curve: LSVCurve) -> LSVCurve:
    """Subtract the iR drop: E_corr = E - I*R, with I = j * area."""
    if curve.ir_corrected:
        return curve
    if curve.resistance_ohm is None or curve.contact_area_cm2 is None:
        raise ValueError("iR correction needs resistance_ohm and contact_area_cm2")
    e = np.asarray(curve.potential_V_RHE, float)
    i_A = np.asarray(curve.current_mA_cm2, float) * curve.contact_area_cm2 / 1000.0
    return LSVCurve(
        potential_V_RHE=list(e - i_A * curve.resistance_ohm),
        current_mA_cm2=curve.current_mA_cm2,
        ir_corrected=True,
        resistance_ohm=curve.resistance_ohm,
        contact_area_cm2=curve.contact_area_cm2,
    )


def overpotential_at(curve: LSVCurve, j_target: float = 10.0,
                     e_eq: float = E_EQ_OER_V) -> float | None:
    """Overpotential (mV) at the first point where j reaches j_target.

    Linear interpolation between the two bracketing samples. Returns None
    if the curve never reaches j_target (the verification layer flags this).
    """
    e = np.asarray(curve.potential_V_RHE, float)
    j = np.asarray(curve.current_mA_cm2, float)
    above = np.nonzero(j >= j_target)[0]
    if above.size == 0 or above[0] == 0:
        return None
    k = above[0]
    e_hit = e[k - 1] + (j_target - j[k - 1]) * (e[k] - e[k - 1]) / (j[k] - j[k - 1])
    return float((e_hit - e_eq) * 1000.0)


def tafel_slope(curve: LSVCurve, j_range: tuple[float, float] = (1.0, 10.0)) -> float | None:
    """Tafel slope (mV/dec): linear fit of E against log10(j) inside j_range."""
    e = np.asarray(curve.potential_V_RHE, float)
    j = np.asarray(curve.current_mA_cm2, float)
    mask = (j >= j_range[0]) & (j <= j_range[1])
    if mask.sum() < 3:
        return None
    slope, _ = np.polyfit(np.log10(j[mask]), e[mask], 1)
    return float(slope * 1000.0)
