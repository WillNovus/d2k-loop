"""Deterministic data-quality checks.

Principle: only verified records become training labels. Every check is a
plain physics or bookkeeping test; no language model decides whether a
number is right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from d2k_loop.schema import Composition, LSVCurve
from d2k_loop.verify.audit import FAIL, PASS, WARN, AuditLog


@dataclass
class Thresholds:
    composition_sum_tol: float = 0.03     # |sum(x) - 1| above this -> WARN
    composition_sum_fail: float = 0.10    # ... above this -> FAIL
    min_points: int = 20                  # LSV samples
    j_target: float = 10.0                # mA/cm^2
    tafel_range_mV_dec: tuple[float, float] = (20.0, 250.0)
    noise_rel_max: float = 0.15           # relative jitter of j in the fit window -> WARN
    noise_rel_fail: float = 0.40          # ... above this the curve is unusable -> FAIL
    descriptor_disagreement_eV: float = 0.20  # ML potential vs DFT spot check
    # OCx24: descriptors come from the computed composition nearest the XRF one
    descriptor_comp_gap_warn: float = 0.10  # total-variation distance -> WARN
    descriptor_comp_gap_fail: float = 0.25  # ... above: descriptors describe another material
    fe_closure_warn_pct: float = 3.0        # |sum of Faradaic efficiencies - 100| -> WARN
    fe_closure_fail_pct: float = 10.0


def check_composition(comp: Composition, log: AuditLog, subject: str,
                      thr: Thresholds | None = None) -> bool:
    thr = thr or Thresholds()
    dev = abs(comp.total - 1.0)
    if any(v < 0 for v in comp.fractions.values()):
        log.add(subject, "ingest", "composition_nonnegative", FAIL, detail="negative fraction")
        return False
    status = PASS if dev <= thr.composition_sum_tol else (
        WARN if dev <= thr.composition_sum_fail else FAIL)
    log.add(subject, "ingest", "composition_sum", status, value=dev,
            threshold=thr.composition_sum_tol)
    return status != FAIL


def check_lsv(curve: LSVCurve, log: AuditLog, subject: str,
              thr: Thresholds | None = None) -> bool:
    """Structural checks on a voltammogram before any metric is extracted."""
    thr = thr or Thresholds()
    e = np.asarray(curve.potential_V_RHE, float)
    j = np.asarray(curve.current_mA_cm2, float)
    ok = True

    if e.size != j.size or e.size < thr.min_points:
        log.add(subject, "lsv", "length", FAIL, value=float(e.size),
                threshold=float(thr.min_points), detail="too few or mismatched samples")
        return False
    if not (np.isfinite(e).all() and np.isfinite(j).all()):
        log.add(subject, "lsv", "finite_values", FAIL, detail="NaN or inf in curve")
        return False
    if not np.all(np.diff(e) > 0):
        log.add(subject, "lsv", "monotonic_potential", FAIL,
                detail="potential sweep not strictly increasing")
        ok = False
    if j.max() < thr.j_target:
        log.add(subject, "lsv", "reaches_target_current", FAIL, value=float(j.max()),
                threshold=thr.j_target, detail="never reaches target current density")
        ok = False
    if not curve.ir_corrected:
        log.add(subject, "lsv", "ir_corrected", WARN,
                detail="not iR-corrected; overpotential is an upper bound")
    if ok:
        log.add(subject, "lsv", "structure", PASS)
    return ok


def check_metrics(eta_mV: float | None, tafel_mV_dec: float | None, curve: LSVCurve,
                  log: AuditLog, subject: str, thr: Thresholds | None = None) -> bool:
    thr = thr or Thresholds()
    if eta_mV is None:
        log.add(subject, "metrics", "eta_extracted", FAIL)
        return False
    if eta_mV <= 0:
        log.add(subject, "metrics", "eta_physical", FAIL, value=eta_mV,
                detail="non-positive OER overpotential")
        return False
    log.add(subject, "metrics", "eta_extracted", PASS, value=eta_mV)

    if tafel_mV_dec is None:
        log.add(subject, "metrics", "tafel_fit", WARN, detail="too few points in fit window")
    else:
        lo, hi = thr.tafel_range_mV_dec
        log.add(subject, "metrics", "tafel_plausible",
                PASS if lo <= tafel_mV_dec <= hi else WARN, value=tafel_mV_dec,
                detail=None if lo <= tafel_mV_dec <= hi else "outside typical OER range")

    # Noise: residual of log10(j) about a straight line in the Tafel window.
    e = np.asarray(curve.potential_V_RHE, float)
    j = np.asarray(curve.current_mA_cm2, float)
    m = (j >= 1.0) & (j <= thr.j_target)
    if m.sum() >= 5:
        logj = np.log10(j[m])
        resid = logj - np.polyval(np.polyfit(e[m], logj, 1), e[m])
        rel = float(np.std(10 ** resid - 1.0))
        status = (PASS if rel <= thr.noise_rel_max
                  else WARN if rel <= thr.noise_rel_fail else FAIL)
        log.add(subject, "metrics", "signal_noise", status, value=rel,
                threshold=thr.noise_rel_max,
                detail="first-crossing overpotential unreliable" if status == FAIL else None)
        if status == FAIL:
            return False
    return True


def check_descriptor_agreement(ml_value_eV: float, dft_value_eV: float, log: AuditLog,
                               subject: str, name: str,
                               thr: Thresholds | None = None) -> bool:
    """ML-potential descriptor vs a DFT spot check (used from M2 on)."""
    thr = thr or Thresholds()
    diff = abs(ml_value_eV - dft_value_eV)
    status = PASS if diff <= thr.descriptor_disagreement_eV else WARN
    log.add(subject, "descriptors", f"ml_vs_dft:{name}", status, value=diff,
            threshold=thr.descriptor_disagreement_eV)
    return status == PASS


def check_ocx24_record(log: AuditLog, subject: str, *, targets: dict[str, float],
                       descriptors: dict[str, float], xrf: Composition,
                       comp_desc: Composition, target_comp: Composition | None = None,
                       fe_total_pct: float | None = None,
                       thr: Thresholds | None = None) -> bool:
    """One OCx24 experimental target joined to computed descriptors.

    Returns False (never a training label) when a target or descriptor is
    missing, the XRF composition is unusable, or the descriptors were computed
    for a different element set or a composition far from the measured one.
    """
    thr = thr or Thresholds()
    ok = True
    bad_t = [k for k, v in targets.items() if not np.isfinite(v)]
    log.add(subject, "ingest", "target_finite", FAIL if bad_t else PASS,
            detail=f"missing: {bad_t}" if bad_t else None)
    bad_d = [k for k, v in descriptors.items() if not np.isfinite(v)]
    log.add(subject, "descriptors", "descriptors_finite", FAIL if bad_d else PASS,
            detail=f"missing: {bad_d}" if bad_d else None)
    ok &= not bad_t and not bad_d
    ok &= check_composition(xrf, log, subject, thr)

    xrf_els = {e for e, v in xrf.fractions.items() if v > 0}
    if target_comp is not None:
        lost = sorted(set(target_comp.elements) - xrf_els)
        log.add(subject, "ingest", "target_elements_found", WARN if lost else PASS,
                detail=f"XRF found none of {lost}: the sample is not the intended alloy"
                if lost else None)
    if xrf_els != set(comp_desc.elements):
        log.add(subject, "descriptors", "descriptor_elements", FAIL,
                detail=f"XRF {sorted(xrf_els)} vs descriptors {comp_desc.elements}")
        ok = False
    gap = xrf.distance(comp_desc)
    status = (PASS if gap <= thr.descriptor_comp_gap_warn
              else WARN if gap <= thr.descriptor_comp_gap_fail else FAIL)
    log.add(subject, "descriptors", "descriptor_composition_gap", status, value=gap,
            threshold=thr.descriptor_comp_gap_warn,
            detail=None if status == PASS else
            f"descriptors computed for {comp_desc.fractions}, XRF measured {xrf.fractions}")
    ok &= status != FAIL

    if fe_total_pct is not None:
        dev = abs(fe_total_pct - 100.0)
        status = (PASS if dev <= thr.fe_closure_warn_pct
                  else WARN if dev <= thr.fe_closure_fail_pct else FAIL)
        log.add(subject, "ingest", "fe_closure", status, value=fe_total_pct,
                threshold=thr.fe_closure_warn_pct,
                detail=None if status == PASS else "Faradaic efficiencies do not sum to 100%")
        ok &= status != FAIL
    return bool(ok)


def check_ocx24_surface_join(log: AuditLog, subject: str, *, published: dict[str, float],
                             recomputed: dict[str, float], spread_columns: list[str],
                             features: dict[str, float], tol: float = 1e-9) -> bool:
    """Adsorption features rebuilt from OCx24's per-surface table for one record.

    Args:
        published: the published aggregates (e.g. `H_wulff_energy`).
        recomputed: the same aggregates rebuilt from the per-surface table
            with the published fallback imitated. They must agree, or the
            surfaces selected are not the authors' (FAIL).
        spread_columns: published columns whose value is the standard
            deviation of the surface energies rather than an energy (the
            authors' fallback bug; WARN, since only those columns are wrong).
        features: the new features, all of which must be finite (FAIL).

    Returns False when the record must not become a label.
    """
    dev = float(np.max(np.abs([recomputed[k] - published[k] for k in published])))
    joined = bool(dev <= tol)
    log.add(subject, "descriptors", "surface_join_reproduces_published",
            PASS if joined else FAIL, value=dev, threshold=tol,
            detail=None if joined else "rebuilt aggregates differ from the published ones: "
            "the surfaces selected are not the authors'")
    log.add(subject, "descriptors", "published_aggregate_is_spread",
            WARN if spread_columns else PASS,
            detail=f"{spread_columns} hold the standard deviation of the surface energies, "
            "not an energy" if spread_columns else None)
    bad = [k for k, v in features.items() if not np.isfinite(v)]
    log.add(subject, "descriptors", "surface_features_finite", FAIL if bad else PASS,
            detail=f"missing: {bad}" if bad else None)
    return joined and not bad
