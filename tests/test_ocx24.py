"""OCx24 loader, checks and baseline harness. No downloaded data needed."""

import math

import numpy as np
import pandas as pd
import pytest

from d2k_loop import ocx24_baseline as ob
from d2k_loop.data.ocx24 import ADSORBATES, AGGREGATIONS, chemical_system, parse_composition
from d2k_loop.data.ocx24_fetch import _fetch_verified, git_blob_sha1
from d2k_loop.schema import Composition
from d2k_loop.verify.audit import AuditLog
from d2k_loop.verify.checks import check_ocx24_record


def test_parse_composition():
    c = parse_composition("Ag-0.085-Au-0.431-Zn-0.485")
    assert c.fractions == {"Ag": 0.085, "Au": 0.431, "Zn": 0.485}
    assert chemical_system(c) == "Ag-Au-Zn"
    for bad in ("Ag-0.5-Au", "0.5-Ag", "Ag-0.5-Ag-0.5"):
        with pytest.raises(ValueError):
            parse_composition(bad)


def test_composition_distance():
    a = Composition(fractions={"Au": 0.5, "Cu": 0.5})
    assert a.distance(a) == 0
    assert a.distance(Composition(fractions={"Au": 1.0, "Cu": 1.0})) == 0  # normalized
    assert math.isclose(a.distance(Composition(fractions={"Au": 0.7, "Cu": 0.3})), 0.2)
    assert a.distance(Composition(fractions={"Pd": 1.0})) == 1


def _check(**kw):
    log = AuditLog()
    args = dict(targets={"v": -1.4}, descriptors={"H": 0.1},
                xrf=Composition(fractions={"Au": 0.5, "Cu": 0.5}),
                comp_desc=Composition(fractions={"Au": 0.5, "Cu": 0.5}))
    args.update(kw)
    ok = check_ocx24_record(log, "s", **args)
    return ok, log.verdict("s")


def test_ocx24_record_checks():
    assert _check() == (True, "PASS")
    assert _check(comp_desc=Composition(fractions={"Au": 0.65, "Cu": 0.35})) == (True, "WARN")
    assert _check(comp_desc=Composition(fractions={"Au": 0.9, "Cu": 0.1})) == (False, "FAIL")
    assert _check(comp_desc=Composition(fractions={"Au": 1.0})) == (False, "FAIL")
    assert _check(targets={"v": float("nan")}) == (False, "FAIL")
    assert _check(descriptors={"H": float("nan")}) == (False, "FAIL")
    assert _check(fe_total_pct=99.0) == (True, "PASS")
    assert _check(fe_total_pct=105.0) == (True, "WARN")
    assert _check(fe_total_pct=80.0) == (False, "FAIL")
    # a target element that XRF did not find: a different alloy than intended, but usable
    assert _check(target_comp=Composition(fractions={"Au": 0.4, "Cu": 0.4, "Hg": 0.2})) == (
        True, "WARN")


def test_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = ob.metrics(y, y)
    assert m["mae"] == 0 and m["r2"] == 1 and math.isclose(m["r2_pearson"], 1)
    m = ob.metrics(y, np.full(4, 2.5))
    assert m["r2"] == 0 and m["r2_pearson"] == 0
    m = ob.metrics(y, 2 * y)  # perfectly correlated but biased: r2 high, R2 low
    assert math.isclose(m["r2_pearson"], 1) and m["r2"] < 0


def _fake_processed(n_systems=12, per=5, seed=0) -> pd.DataFrame:
    """A processed-table look-alike where HER voltage depends on the H energy."""
    rng = np.random.default_rng(seed)
    pool = ["Ag", "Au", "Cu", "Pd", "Zn", "Sn"]
    rows = []
    for s in range(n_systems):
        els = sorted(rng.choice(pool, 2, replace=False))
        for k in range(per):
            x = rng.uniform(0.1, 0.9)
            comp = f"{els[0]}-{x:.3f}-{els[1]}-{1 - x:.3f}"
            e = {f"{a}_{g}_energy": rng.normal() for a in ADSORBATES for g in AGGREGATIONS}
            row = {"sample id": f"s{s}_{k}", "source": "vsp" if k % 2 else "uoft",
                   "composition": comp, "xrf comp": comp,
                   "computational_comp_nearest_xrf": comp, "elements": "".join(els),
                   "matched": False, "loco_cv": s, **e}
            row["voltage"] = 3.0 + 0.1 * rng.normal()
            row["voltage_she"] = -1.4 + 0.15 * e["H_mean_energy"] + 0.01 * rng.normal()
            rows.append(row)
    return pd.DataFrame(rows)


def test_baseline_end_to_end(tmp_path):
    (tmp_path / "processed_data").mkdir()
    _fake_processed().to_csv(tmp_path / "processed_data" / "HER_40_70_all.csv")
    res = ob.run(tmp_path, tmp_path / "out", reactions=("HER",), cvs=("loco",),
                 feature_sets=("composition", "ads_mean"), models=("linear",), n_jobs=1,
                 log_fn=lambda *_: None)
    m = res.metrics.set_index(["features", "model"])
    assert m.loc[("ads_mean", "linear"), "r2"] > 0.9
    assert m.loc[("ads_mean", "linear"), "mae"] < m.loc[("none", "mean"), "mae"]
    assert (tmp_path / "out" / "report.md").exists()
    # every sample predicted exactly once, and LOCO never trains on its own system
    p = res.predictions
    assert p.groupby(["features", "model"]).sample_id.nunique().eq(60).all()
    df = res.data["HER"]
    for test in ob.cv_folds(df, "loco"):
        train = np.setdiff1d(np.arange(len(df)), test)
        assert not set(df.system[test]) & set(df.system[train])


def test_fake_table_failing_record_is_excluded(tmp_path):
    df = _fake_processed()
    df.loc[0, "computational_comp_nearest_xrf"] = "Pt-1.0"
    (tmp_path / "processed_data").mkdir()
    df.to_csv(tmp_path / "processed_data" / "HER_40_70_all.csv")
    res = ob.run(tmp_path, None, reactions=("HER",), cvs=("loco",),
                 feature_sets=("ads_mean",), models=("linear",), n_jobs=1,
                 log_fn=lambda *_: None)
    assert len(res.data["HER"]) == len(df) - 1
    assert "s0_0" not in set(res.data["HER"]["sample id"])


def test_git_blob_sha1_and_cached_fetch(tmp_path):
    f = tmp_path / "hello.txt"
    f.write_bytes(b"hello\n")
    assert git_blob_sha1(f) == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object
    # a file already present with the right hash is not downloaded again
    res = _fetch_verified("http://invalid.invalid/x", f,
                          "ce013625030ba8dba906f756967f9e9ca394464a", git_blob_sha1)
    assert res.status == "present"


def test_trace_element_does_not_blow_up_composition_baseline():
    """An element seen only at trace level in training, dominant in the test system
    (Hg in OCx24): unscaled ridge stays sane, standardized least squares does not."""
    rng = np.random.default_rng(0)
    n = 60
    x_au = rng.uniform(0.2, 0.8, n)
    x_hg = np.zeros(n)
    x_hg[:2] = [0.001, 0.016]  # trace Hg in two training samples
    X = np.column_stack([x_au, 1 - x_au - x_hg, x_hg])
    y = -1.4 + 0.2 * x_au + 0.02 * rng.normal(size=n)
    y[:2] += [0.05, -0.05]  # noise the model can chase with a huge Hg coefficient
    test = np.array([[0.2, 0.2, 0.6]])
    sane = ob.make_model("ridge", scale=ob.scales("composition")).fit(X, y).predict(test)[0]
    wild = ob.make_model("linear", scale=True).fit(X, y).predict(test)[0]
    assert -2.0 < sane < -1.0
    assert abs(wild - sane) > 1.0
