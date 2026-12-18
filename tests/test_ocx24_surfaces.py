"""Per-surface OCx24 features and the M1 follow-up study. No downloaded data needed."""

import math

import numpy as np
import pandas as pd
import pytest

from d2k_loop.data.ocx24 import ADSORBATES, parse_composition
from d2k_loop.data.ocx24_surfaces import (
    COMP_FILE,
    DG_H_CORRECTION,
    KB_EV,
    T_BOLTZ,
    aggregate,
    her_volcano,
    sample_features,
)
from d2k_loop.verify.audit import AuditLog
from d2k_loop.verify.checks import check_ocx24_surface_join


def _surfaces(energies, bulk="b1", comp="Ag-0.5-Au-0.5", wulff=None, cleavage=None):
    n = len(energies)
    df = pd.DataFrame({"bulk_id": bulk, "slab_comp": comp,
                       "facet_fraction_on_wulff_not_normalized": wulff or [np.nan] * n,
                       "cleavage_energy": cleavage or [np.nan] * n})
    for a in ADSORBATES:
        df[f"{a}_min_sp_e"] = energies
    df["system"] = "".join(comp.split("-")[::2])
    return df


def test_aggregate_statistics_and_wulff_weights():
    a = _surfaces([0.1, 0.3, 0.5], bulk="a", wulff=[3.0, 2.0, 0.0])
    b = _surfaces([1.0, 1.0], bulk="b")  # no facet fractions: ignored by the Wulff average
    out = aggregate(pd.concat([a, b]), "H")
    assert math.isclose(out["mean"], 0.58)
    assert out["min"] == 0.1 and out["max"] == 1.0 and out["median"] == 0.5
    assert math.isclose(out["wulff"], 0.6 * 0.1 + 0.4 * 0.3)  # normalized within bulk a
    assert not out["wulff_fallback"] and out["boltz_fallback"]


def test_fallback_imitates_the_published_bug():
    s = _surfaces([0.0, 0.2, 0.4])
    fixed, published = aggregate(s, "H", "mean"), aggregate(s, "H", "std")
    assert fixed["wulff_fallback"] and fixed["boltz_fallback"]
    assert math.isclose(fixed["wulff"], 0.2) and math.isclose(fixed["boltz"], 0.2)
    sd = float(np.std([0.0, 0.2, 0.4]))
    assert math.isclose(published["wulff"], sd) and math.isclose(published["boltz"], sd)
    with pytest.raises(ValueError):
        aggregate(s, "H", "median")


def test_boltzmann_weighting():
    s = _surfaces([0.0, 0.1], cleavage=[1.0, 1.05])
    kt = KB_EV * T_BOLTZ
    w = np.exp(-0.1 / kt) * np.exp(-0.05 / kt)
    assert math.isclose(aggregate(s, "H")["boltz"], 0.1 * w / (1 + w))


def test_her_volcano():
    v = her_volcano(_surfaces([-DG_H_CORRECTION, 0.0, -0.5]))
    assert math.isclose(v["H_dg_absmin"], 0.0, abs_tol=1e-12)
    assert math.isclose(v["H_dg_frac"], 1 / 3)


def _row(sid, xrf, nearest, bulk=np.nan):
    return {"sample id": sid, "xrf": parse_composition(xrf),
            "computational_comp_nearest_xrf": nearest, "bulk_id": bulk}


def test_sample_features_selection_and_xrf_estimate():
    surf = pd.concat([_surfaces([0.0, 0.0], bulk="lo", comp="Ag-0.25-Au-0.75"),
                      _surfaces([1.0, 1.0], bulk="hi", comp="Ag-0.75-Au-0.25"),
                      _surfaces([5.0], bulk="far", comp="Cu-1.0")])
    proc = pd.DataFrame([_row("mid", "Ag-0.5-Au-0.5", "Ag-0.25-Au-0.75"),
                         _row("exact", "Ag-0.75-Au-0.25", "Ag-0.75-Au-0.25"),
                         _row("xrd", "Ag-0.5-Au-0.5", "Ag-0.25-Au-0.75", bulk="hi"),
                         _row("unknown_bulk", "Ag-0.5-Au-0.5", "Ag-0.25-Au-0.75", bulk="zz")])
    near = sample_features(proc, surf, ("H",))
    assert near["H_mean"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert near["surface_source"].tolist() == ["composition", "composition", "bulk",
                                               "composition"]
    at_xrf = sample_features(proc, surf, ("H",), at="xrf")
    assert math.isclose(at_xrf.at[0, "H_mean"], 0.5)  # equidistant: equal weights
    assert at_xrf.at[1, "H_mean"] == 1.0 and at_xrf.at[1, "xrf_weights"] == {
        "Ag-0.75-Au-0.25": 1.0}
    assert at_xrf.at[2, "H_mean"] == 1.0  # an XRD-matched bulk is kept as is
    assert "Cu-1.0" not in str(at_xrf["xrf_weights"].tolist())  # other systems never mix in


def test_surface_join_check():
    def run(**kw):
        log = AuditLog()
        args = dict(published={"H_mean": 0.1}, recomputed={"H_mean": 0.1}, spread_columns=[],
                    features={"H_p10": -0.2})
        args.update(kw)
        return check_ocx24_surface_join(log, "s", **args), log.verdict("s")

    assert run() == (True, "PASS")
    assert run(spread_columns=["H_wulff_energy"]) == (True, "WARN")
    assert run(recomputed={"H_mean": 0.2}) == (False, "FAIL")
    assert run(published={"H_mean": float("nan")}) == (False, "FAIL")
    assert run(features={"H_p10": float("nan")}) == (False, "FAIL")


# ----------------------------------------------------------------- end to end, synthetic

def _fake_world(tmp_path, seed=0):
    """Computed surfaces plus a processed HER table whose voltage depends on the 10th
    percentile of H energies (a quantity the published mean does not carry)."""
    from d2k_loop.data.ocx24_surfaces import load_surfaces

    rng = np.random.default_rng(seed)
    pool = ["Ag", "Au", "Cu", "Pd", "Zn", "Sn", "Ni"]
    pairs = [tuple(sorted(p)) for p in {frozenset(rng.choice(pool, 2, replace=False))
                                        for _ in range(60)}][:14]
    surf, rows = [], []
    for s, (a, b) in enumerate(pairs):
        comps = [f"{a}-{x:.2f}-{b}-{1 - x:.2f}" for x in (0.25, 0.5, 0.75)]
        for j, c in enumerate(comps):
            n = 8
            e_h = rng.normal(0.0, 0.1, n) + rng.normal(0.0, 0.4) * (rng.random(n) < 0.3)
            df = pd.DataFrame({"bulk_id": [f"{c}_bulk"] * n, "slab_comp": c,
                               "facet_fraction_on_wulff_not_normalized":
                                   rng.random(n) if j == 0 else np.full(n, np.nan),
                               "cleavage_energy": rng.random(n) if j == 1 else np.full(n, np.nan)})
            for ad in ADSORBATES:
                df[f"{ad}_min_sp_e"] = e_h if ad == "H" else rng.normal(0, 0.3, n)
            surf.append(df)
        for k in range(5):
            x = rng.uniform(0.2, 0.8)
            xrf = f"{a}-{x:.3f}-{b}-{1 - x:.3f}"
            nearest = comps[int(np.argmin([abs(x - q) for q in (0.25, 0.5, 0.75)]))]
            rows.append({"sample id": f"s{s}_{k}", "source": "vsp", "composition": xrf,
                         "xrf comp": xrf, "computational_comp_nearest_xrf": nearest,
                         "bulk_id": np.nan, "elements": a + b, "matched": False,
                         "loco_cv": s, "voltage": 3.0})
    surf = pd.concat(surf, ignore_index=True)
    (tmp_path / COMP_FILE.parent).mkdir(parents=True)
    surf.to_csv(tmp_path / COMP_FILE, index=False)
    proc = pd.DataFrame(rows)
    proc["xrf"] = proc["xrf comp"].map(parse_composition)
    pub = sample_features(proc, load_surfaces(tmp_path), ADSORBATES, fallback="std")
    for ad in ADSORBATES:
        for g in ("mean", "wulff", "boltz"):
            proc[f"{ad}_{g}_energy"] = pub[f"{ad}_{g}"]
    proc["voltage_she"] = -1.4 + 0.5 * pub["H_p10"] + 0.005 * rng.normal(size=len(proc))
    return proc.drop(columns="xrf")


def test_study_end_to_end(tmp_path):
    pytest.importorskip("pymatgen")  # elemental features
    from d2k_loop import ocx24_surface_study as st

    proc = _fake_world(tmp_path)
    proc.loc[0, "H_mean_energy"] += 0.5  # a record whose published value cannot be rebuilt
    (tmp_path / "processed_data").mkdir()
    proc.to_csv(tmp_path / "processed_data" / "HER_40_70_all.csv")
    study = st.run(tmp_path, tmp_path / "out", reactions=("HER",), cvs=("loco",),
                   models=("ridge", "linear"), curve_models=("ridge",), curve_reps=2, n_jobs=1,
                   log_fn=lambda *_: None)
    her = study.data["HER"]
    assert len(her) == len(proc) - 1 and "s0_0" not in set(her["sample id"])
    d, lo, hi = st.paired_delta(study.predictions, "HER", "voltage_she", *st.PRIMARY)
    assert hi < 0  # the planted dependence on the H-energy spread is found
    curve = study.curve.groupby(["n_systems", "features"]).size()
    assert curve.loc[(10, "elemental")] == 2
    assert study.calibration.empty  # no GP in this run
    cal = st.gp_calibration(her, "HER", "voltage_she", "elemental+surf", n_jobs=1)
    assert 0 <= cal["cover_50"] <= cal["cover_90"] <= cal["cover_95"] <= 1
    report = (tmp_path / "out" / "report.md").read_text()
    assert "Adsorption energies add predictive value" in report
