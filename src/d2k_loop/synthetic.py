"""Synthetic ternary library for demos and tests.

THIS IS NOT REAL DATA. It is a made-up Ni-Fe-V landscape with a smooth
optimum, used to exercise the pipeline end to end before real data is
plugged in. A few curves are deliberately corrupted so the verification
layer has something to catch.
"""

from __future__ import annotations

import numpy as np

from d2k_loop.schema import Composition, LibraryPoint, LSVCurve

ELEMENTS = ["Fe", "Ni", "V"]
OPTIMUM = {"Fe": 0.13, "Ni": 0.85, "V": 0.02}  # arbitrary choice for the demo


def true_eta_mV(x: np.ndarray) -> np.ndarray:
    """Hidden ground-truth overpotential at 10 mA/cm^2 (mV) for fractions [Fe, Ni, V]."""
    opt = np.array([OPTIMUM[e] for e in ELEMENTS])
    d2 = np.sum((np.atleast_2d(x) - opt) ** 2, axis=1)
    return 320.0 + 160.0 * (1.0 - np.exp(-d2 / (2 * 0.12 ** 2)))


def lsv_from_eta(eta_mV: float, tafel_mV_dec: float, rng: np.random.Generator,
                 noise: float = 0.03, j_lim: float = 200.0) -> LSVCurve:
    """Tafel kinetics with a mass-transport limit j_lim (mA/cm^2), plus noise."""
    e = np.linspace(1.25, 1.85, 241)
    j_kin = 10.0 * 10 ** ((e - 1.23 - eta_mV / 1000.0) / (tafel_mV_dec / 1000.0))
    j = j_kin / (1.0 + j_kin / j_lim)
    j = j * (1.0 + noise * rng.standard_normal(e.size))
    return LSVCurve(potential_V_RHE=list(e), current_mA_cm2=list(np.clip(j, 1e-6, None)),
                    ir_corrected=True)


def make_library(n_points: int = 80, seed: int = 7, n_faulty: int = 6) -> list[LibraryPoint]:
    rng = np.random.default_rng(seed)
    # Gradient-like coverage, biased toward Ni-rich compositions.
    x = rng.dirichlet([1.5, 4.0, 0.8], size=n_points)
    eta = true_eta_mV(x)
    points = []
    for i, (xi, eta_i) in enumerate(zip(x, eta, strict=True)):
        tafel = float(rng.uniform(40, 70))
        curve = lsv_from_eta(float(eta_i), tafel, rng)
        comp = Composition(fractions={e: float(v) for e, v in zip(ELEMENTS, xi, strict=True)})
        points.append(LibraryPoint(point_id=f"P{i:03d}", library_id="synthetic-NiFeV",
                                   composition=comp, lsv=curve,
                                   provenance={"source": "synthetic"}))

    # Deliberate faults for the verifier to catch.
    faults = rng.choice(n_points, size=n_faulty, replace=False)
    kinds = ["no_target", "nan", "bad_sweep", "comp_sum", "noisy", "not_ir"]
    for idx, kind in zip(faults, kinds, strict=True):
        p = points[idx]
        p.provenance["injected_fault"] = kind
        j = np.asarray(p.lsv.current_mA_cm2)
        if kind == "no_target":  # e.g. lost droplet contact: current stays tiny
            p.lsv.current_mA_cm2 = list(j * 0.02)
        elif kind == "nan":
            j[len(j) // 2] = np.nan
            p.lsv.current_mA_cm2 = list(j)
        elif kind == "bad_sweep":
            e = list(p.lsv.potential_V_RHE)
            e[50], e[51] = e[51], e[50]
            p.lsv.potential_V_RHE = e
        elif kind == "comp_sum":
            p.composition = Composition(fractions={k: v * 1.2 for k, v in
                                                   p.composition.fractions.items()})
        elif kind == "noisy":
            p.lsv.current_mA_cm2 = list(np.abs(j * (1 + 0.6 * rng.standard_normal(j.size))))
        elif kind == "not_ir":
            p.lsv.ir_corrected = False
    return points
