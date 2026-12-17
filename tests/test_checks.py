import numpy as np

from d2k_loop.schema import Composition, LSVCurve
from d2k_loop.verify.audit import AuditLog
from d2k_loop.verify.checks import check_composition, check_descriptor_agreement, check_lsv


def good_curve():
    e = np.linspace(1.25, 1.85, 200)
    j = 10.0 * 10 ** ((e - 1.23 - 0.35) / 0.05)
    return LSVCurve(potential_V_RHE=list(e), current_mA_cm2=list(j), ir_corrected=True)


def test_good_curve_passes():
    log = AuditLog()
    assert check_lsv(good_curve(), log, "p")
    assert log.verdict("p") == "PASS"


def test_nan_curve_fails():
    c = good_curve()
    c.current_mA_cm2[10] = float("nan")
    log = AuditLog()
    assert not check_lsv(c, log, "p")
    assert log.verdict("p") == "FAIL"


def test_non_monotonic_sweep_fails():
    c = good_curve()
    c.potential_V_RHE[5], c.potential_V_RHE[6] = c.potential_V_RHE[6], c.potential_V_RHE[5]
    log = AuditLog()
    assert not check_lsv(c, log, "p")


def test_missing_ir_correction_warns():
    c = good_curve()
    c.ir_corrected = False
    log = AuditLog()
    assert check_lsv(c, log, "p")
    assert log.verdict("p") == "WARN"


def test_composition_sum():
    log = AuditLog()
    assert check_composition(Composition(fractions={"Ni": 0.9, "Fe": 0.1}), log, "a")
    assert not check_composition(Composition(fractions={"Ni": 1.0, "Fe": 0.3}), log, "b")
    assert log.verdict("a") == "PASS" and log.verdict("b") == "FAIL"


def test_descriptor_disagreement_flagged():
    log = AuditLog()
    assert check_descriptor_agreement(1.00, 1.05, log, "s", "dG_OH")
    assert not check_descriptor_agreement(1.00, 1.50, log, "t", "dG_OH")
