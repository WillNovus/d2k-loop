"""M1 follow-up: adsorption features rebuilt from OCx24's per-surface energies.

Plan, fixed before any model was fit: docs/M1_surface_features_plan.md.

Question: do computed adsorption energies predict HER activity beyond what
composition gives, once they are aggregated without the published tables'
fallback bug and their spread over surfaces is kept?

Primary test (one): HER, leave one chemical system out, ridge;
ΔMAE = MAE(elemental + surf) − MAE(elemental), 95% interval from resampling
chemical systems. A benefit is claimed only if the interval lies below zero.

Feature sets added to M1's (see `build`):
  surf          H and OH (all six adsorbates for CO2RR): mean, 10th percentile,
                median, 90th percentile over surfaces; plus, for HER, the
                smallest |ΔG_H| and the fraction of surfaces with |ΔG_H| ≤ 0.2 eV
  surf@xrf      surf estimated at the XRF composition
  fixed_wulff,  the published aggregates with the intended fallback (the mean)
  fixed_boltz
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning

from d2k_loop import ocx24_baseline as base
from d2k_loop.data.ocx24 import load_processed
from d2k_loop.data.ocx24_surfaces import VOLCANO, load_surfaces, sample_features
from d2k_loop.verify.audit import FAIL, WARN, AuditLog
from d2k_loop.verify.checks import check_ocx24_surface_join

SURF_STATS = ("mean", "p10", "median", "p90")
PRIMARY = (("elemental+surf", "ridge"), ("elemental", "ridge"))
ADS = base.ADSORBATES_FOR
COVERAGE_LEVELS = (0.5, 0.9, 0.95)
CURVE_SIZES = (10, 20, 30)
CURVE_REPS = 20


def surf_columns(reaction: str, prefix: str = "fix_") -> list[str]:
    cols = [f"{prefix}{a}_{s}" for a in ADS[reaction] for s in SURF_STATS]
    return cols + ([f"{prefix}{v}" for v in VOLCANO] if reaction == "HER" else [])


def build(df: pd.DataFrame, feature_set: str, reaction: str) -> pd.DataFrame:
    """M1 feature sets plus surf, surf@xrf, fixed_wulff and fixed_boltz, joined by '+'."""
    parts = []
    for part in feature_set.split("+"):
        if part == "surf":
            parts.append(df[surf_columns(reaction, "fix_")])
        elif part == "surf@xrf":
            parts.append(df[surf_columns(reaction, "xrf_")])
        elif part in ("fixed_wulff", "fixed_boltz"):
            g = part.split("_")[1]
            parts.append(df[[f"fix_{a}_{g}" for a in ADS[reaction]]])
        else:
            parts.append(base.build_features(df, part, reaction))
    return pd.concat(parts, axis=1)


# --------------------------------------------------------------------------- data

def prepare(root: Path, reactions, log: AuditLog) -> dict[str, pd.DataFrame]:
    """Load each processed table, rebuild its features from the surfaces, check every record."""
    surfaces = load_surfaces(root)
    data = {}
    for reaction in reactions:
        df = load_processed(root, reaction)
        base.verify(df, reaction, log)
        ads = ADS[reaction]
        pub = sample_features(df, surfaces, ads, fallback="std")
        fix = sample_features(df, surfaces, ads, fallback="mean")
        xrf = sample_features(df, surfaces, ads, fallback="mean", at="xrf")
        df = df.join(fix.add_prefix("fix_")).join(xrf.add_prefix("xrf_"))
        verdicts = []
        for i, r in df.iterrows():
            subject = f"{reaction}:{r['sample id']}"
            cols = [f"{a}_{g}" for a in ads for g in ("mean", "wulff", "boltz")]
            check_ocx24_surface_join(
                log, subject,
                published={c: float(r[f"{c}_energy"]) for c in cols},
                recomputed={c: float(pub.at[i, c]) for c in cols},
                spread_columns=[f"{a}_{g}_energy" for a in ads for g in ("wulff", "boltz")
                                if fix.at[i, f"{a}_{g}_fallback"]],
                features={c: float(r[c]) for c in (*surf_columns(reaction, "fix_"),
                                                   *surf_columns(reaction, "xrf_"))})
            verdicts.append(log.verdict(subject))
        df["verdict"] = verdicts
        data[reaction] = df[df["verdict"] != FAIL].reset_index(drop=True)
    return data


# --------------------------------------------------------------------------- analyses

def grid(reaction: str, cv: str) -> list[tuple[str, str]]:
    """(features, model) pairs from the plan; the training mean is added by `run`."""
    if reaction == "HER" and cv == "loco":
        pairs = [(f, m) for m in ("ridge", "rf", "gp")
                 for f in ("elemental", "surf", "elemental+surf")]
        pairs += [("composition", "ridge"), ("surf@xrf", "ridge"), ("elemental+surf@xrf", "ridge")]
        pairs += [(f"{f}{e}", "linear") for f in ("ads_mean", "ads_wulff", "fixed_wulff",
                                                   "ads_boltz", "fixed_boltz")
                  for e in ("", "+elemental")]
        return pairs
    if reaction == "HER":
        return [(f"{f}{e}", "linear") for f in ("ads_wulff", "fixed_wulff", "ads_boltz",
                                                 "fixed_boltz") for e in ("", "+elemental")]
    if cv == "loco":
        return [(f, "rf") for f in ("elemental", "surf", "elemental+surf",
                                    "ads_boltz+elemental", "fixed_boltz+elemental")]
    return [(f, "rf") for f in ("ads_boltz+elemental", "fixed_boltz+elemental")]


def paired_delta(preds: pd.DataFrame, reaction: str, target: str, a: tuple[str, str],
                 b: tuple[str, str], cv: str = "loco", seed: int = 0) -> tuple[float, float, float]:
    """MAE(a) − MAE(b) on the same samples, with a 95% interval over resampled systems."""
    sel = (preds.reaction == reaction) & (preds.target == target) & (preds.cv == cv)
    pa = preds[sel & (preds.features == a[0]) & (preds.model == a[1])].reset_index(drop=True)
    pb = preds[sel & (preds.features == b[0]) & (preds.model == b[1])].reset_index(drop=True)
    if pa.empty or pb.empty or not (pa.sample_id == pb.sample_id).all():
        raise ValueError(f"no paired predictions for {a} and {b}")
    ea, eb = (pa.pred - pa.y).abs().to_numpy(), (pb.pred - pb.y).abs().to_numpy()
    lo, hi = base.group_bootstrap(pa.system.to_numpy(), lambda i: ea[i].mean() - eb[i].mean(),
                                  seed=seed)
    return float(ea.mean() - eb.mean()), lo, hi


def primary_sensitivity(preds: pd.DataFrame, seed: int = 0, n_seeds: int = 20,
                        n_perm: int = 20_000) -> dict:
    """How fragile the primary verdict is; none of this changes the decision rule.

    Upper interval bound under other bootstrap seeds; a sign-flip permutation
    test on per-system error differences (one-sided in the planned direction,
    and two-sided); the number of systems helped; ΔMAE without the system
    that benefits most.
    """
    a, b = PRIMARY
    his = [paired_delta(preds, "HER", "voltage_she", a, b, seed=s)[2]
           for s in range(seed + 1, seed + 1 + n_seeds)]
    sel = (preds.reaction == "HER") & (preds.target == "voltage_she") & (preds.cv == "loco")
    pa = preds[sel & (preds.features == a[0]) & (preds.model == a[1])].reset_index(drop=True)
    pb = preds[sel & (preds.features == b[0]) & (preds.model == b[1])].reset_index(drop=True)
    ea, eb = (pa.pred - pa.y).abs(), (pb.pred - pb.y).abs()
    per_sys = (ea - eb).groupby(pa.system).sum()
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], (n_perm, len(per_sys)))
    null = flips @ per_sys.to_numpy()
    obs = float(per_sys.sum())
    top = per_sys.idxmin()
    keep = (pa.system != top).to_numpy()
    return {"hi_min": float(min(his)), "hi_max": float(max(his)),
            "hi_below_zero": int(sum(h < 0 for h in his)), "n_seeds": n_seeds,
            "p_one_sided": float(np.mean(null <= obs)),
            "p_two_sided": float(np.mean(np.abs(null) >= abs(obs))),
            "systems_helped": int((per_sys < 0).sum()), "n_systems": len(per_sys),
            "top_system": str(top),
            "delta_without_top": float(ea[keep].mean() - eb[keep].mean())}


def _gp_fold(X, y, test, seed):
    train = np.setdiff1d(np.arange(len(y)), test)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est = base.make_model("gp", seed).fit(X[train], y[train])
    mu, sd = est.predict(X[test], return_std=True)
    return test, mu, sd


def gp_calibration(df: pd.DataFrame, reaction: str, target: str, feature_set: str,
                   seed: int = 0, n_jobs: int = -1) -> dict:
    """Coverage of central predictive intervals under leave-one-system-out."""
    X = build(df, feature_set, reaction).to_numpy(float)
    y = base.target_values(df, target)
    mu, sd = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for test, m, s in Parallel(n_jobs=n_jobs)(delayed(_gp_fold)(X, y, t, seed)
                                              for t in base.cv_folds(df, "loco")):
        mu[test], sd[test] = m, s
    z = np.abs(y - mu) / sd
    out = {"features": feature_set, "n": len(y), "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
           "rms_sd": float(np.sqrt(np.mean(sd ** 2)))}
    for lvl in COVERAGE_LEVELS:
        out[f"cover_{int(lvl * 100)}"] = float(np.mean(z <= norm.ppf(0.5 + lvl / 2)))
    return out


def _curve_fold(Xs, y, groups, test_sys, size, rep_seed, model):
    """Abs errors on one held-out system, training on `size` random other systems."""
    others = np.array(sorted(set(groups) - {test_sys}))
    rng = np.random.default_rng(rep_seed)
    chosen = others if size >= len(others) else rng.choice(others, size, replace=False)
    train = np.flatnonzero(np.isin(groups, chosen))
    test = np.flatnonzero(groups == test_sys)
    errs = []
    for X in Xs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            est = base.make_model(model, rep_seed).fit(X[train], y[train])
        errs.append(np.abs(est.predict(X[test]) - y[test]))
    return errs


def learning_curve(df: pd.DataFrame, reaction: str, target: str, feature_sets: tuple[str, ...],
                   model: str = "ridge", seed: int = 0, n_jobs: int = -1,
                   reps: int = CURVE_REPS) -> pd.DataFrame:
    """MAE vs number of training systems; each repeat uses the same subsets for every set."""
    Xs = [build(df, f, reaction).to_numpy(float) for f in feature_sets]
    y = base.target_values(df, target)
    groups = df["system"].to_numpy()
    systems = sorted(set(groups))
    full = len(systems) - 1
    rows = []
    for size in (*[s for s in CURVE_SIZES if s < full], full):
        for rep in range(1 if size == full else reps):
            res = Parallel(n_jobs=n_jobs)(
                delayed(_curve_fold)(Xs, y, groups, s, size, seed * 100_003 + rep * 1009 + i,
                                     model)
                for i, s in enumerate(systems))
            for k, f in enumerate(feature_sets):
                rows.append({"model": model, "n_systems": size, "rep": rep, "features": f,
                             "mae": float(np.concatenate([r[k] for r in res]).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run

@dataclass
class Study:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    calibration: pd.DataFrame
    curve: pd.DataFrame
    data: dict[str, pd.DataFrame]
    log: AuditLog


def run(root: str | Path = "data/raw/ocx24", out: str | Path | None = "results/ocx24_surfaces",
        reactions: tuple[str, ...] = ("HER", "CO2R"), cvs: tuple[str, ...] = ("loco", "loo"),
        models: tuple[str, ...] | None = None, curve_models: tuple[str, ...] = ("ridge", "gp"),
        curve_reps: int = CURVE_REPS, seed: int = 0, n_jobs: int = -1, log_fn=print) -> Study:
    """Every analysis in the plan. HER is required: the primary test is on HER.

    `models` keeps only grid entries fitted with those models (the training mean
    always runs); the Gaussian-process calibration runs when "gp" is kept.
    """
    if "HER" not in reactions:
        raise ValueError("the primary test needs HER")
    root = Path(root)
    log = AuditLog()
    data = prepare(root, reactions, log)
    rows, preds = [], []
    for reaction, df in data.items():
        groups = df["system"].to_numpy()
        for target in base.TARGETS[reaction]:
            y = base.target_values(df, target)
            for cv in cvs:
                folds = base.cv_folds(df, cv)
                pairs = [(f, mm) for f, mm in grid(reaction, cv) if models is None or mm in models]
                for fset, model in ([("none", "mean")] if cv == "loco" else []) + pairs:
                    t0 = time.time()
                    X = build(df, fset, reaction).to_numpy(float)
                    p = base.out_of_fold(X, y, folds, model, seed, n_jobs,
                                         scale=base.scales(fset))
                    m = base.metrics(y, p)
                    ae = np.abs(p - y)
                    lo, hi = base.group_bootstrap(groups, lambda i, ae=ae: ae[i].mean(), seed=seed)
                    rows.append({"reaction": reaction, "target": target, "cv": cv,
                                 "features": fset, "model": model, "n": len(y), **m,
                                 "mae_lo": lo, "mae_hi": hi, "seconds": round(time.time() - t0, 2)})
                    preds.append(pd.DataFrame({
                        "reaction": reaction, "target": target, "cv": cv, "features": fset,
                        "model": model, "sample_id": df["sample id"], "system": df["system"],
                        "verdict": df["verdict"], "y": y, "pred": p}))
                    log_fn(f"{reaction:4s} {target:11s} {cv:4s} {fset:22s} {model:6s} "
                           f"MAE={m['mae']:.4g} R2={m['r2']:+.2f}")
    her = data["HER"]
    cal = pd.DataFrame([gp_calibration(her, "HER", "voltage_she", f, seed, n_jobs)
                        for f in ("elemental", "elemental+surf")
                        if models is None or "gp" in models])
    curve = pd.concat([learning_curve(her, "HER", "voltage_she", ("elemental", "elemental+surf"),
                                      mm, seed, n_jobs, curve_reps) for mm in curve_models],
                      ignore_index=True)
    log_fn("calibration and learning curve done")
    study = Study(pd.DataFrame(rows), pd.concat(preds, ignore_index=True), cal, curve, data, log)
    if out is not None:
        write_outputs(study, Path(out), seed)
    return study


def rewrite_report(root: str | Path = "data/raw/ocx24",
                   out: str | Path = "results/ocx24_surfaces", seed: int = 0) -> Study:
    """Rebuild report.md from a finished run's CSVs without refitting (the data are reloaded
    and rechecked, which takes about a minute)."""
    out = Path(out)
    m = pd.read_csv(out / "metrics.csv")
    log = AuditLog()
    data = prepare(Path(root), tuple(m.reaction.unique()), log)
    study = Study(m, pd.read_csv(out / "predictions.csv"), pd.read_csv(out / "calibration.csv"),
                  pd.read_csv(out / "learning_curve.csv"), data, log)
    write_outputs(study, out, seed)
    return study


# --------------------------------------------------------------------------- report

def _ci(d: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{d:+.{digits}f} (95% CI {lo:+.{digits}f} to {hi:+.{digits}f})"


def _row(m: pd.DataFrame, reaction, target, cv, fset, model):
    r = m[(m.reaction == reaction) & (m.target == target) & (m.cv == cv)
          & (m.features == fset) & (m.model == model)]
    return None if r.empty else r.iloc[0]


def _top10(preds: pd.DataFrame, fset: str, model: str) -> tuple[int, int]:
    d = preds[(preds.reaction == "HER") & (preds.cv == "loco") & (preds.features == fset)
              & (preds.model == model)]
    k = max(1, round(0.1 * len(d)))
    return len(set(d.nlargest(k, "y").sample_id) & set(d.nlargest(k, "pred").sample_id)), k


def write_outputs(s: Study, out: Path, seed: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s.metrics.to_csv(out / "metrics.csv", index=False)
    s.predictions.to_csv(out / "predictions.csv", index=False)
    s.calibration.to_csv(out / "calibration.csv", index=False)
    s.curve.to_csv(out / "learning_curve.csv", index=False)
    s.log.write(out)
    m, P = s.metrics, s.predictions
    her = s.data["HER"]
    V = "voltage_she"
    L = ["# OCx24: adsorption features rebuilt from per-surface energies", "",
         "Plan, fixed before any model was fit: `docs/M1_surface_features_plan.md`. "
         "Validation is leave-one-chemical-system-out (LOCO) unless stated; intervals resample "
         "chemical systems. R² is 1 − SSE/SST; r² is squared Pearson correlation (the paper's "
         "R²).", ""]

    # ---- join and the published-table bug
    L += ["## The join, and a bug in the published Wulff and Boltzmann values", ""]
    for reaction, df in s.data.items():
        subj = [r for r in s.log.records if r["subject"].startswith(reaction + ":")]
        join = [r for r in subj if r["check"] == "surface_join_reproduces_published"]
        worst = max(r["value"] for r in join)
        n_fail = sum(r["status"] == FAIL for r in join)
        a0 = ADS[reaction][0]
        nw = int(df[f"fix_{a0}_wulff_fallback"].sum())
        nb = int(df[f"fix_{a0}_boltz_fallback"].sum())
        L.append(f"- **{reaction}**: {len(join)} records; the rebuilt aggregates reproduce the "
                 f"published ones to {worst:.1e} eV once the authors' fallback is imitated "
                 f"({n_fail} records failed the join). In {nw} of {len(df)} samples the published "
                 f"Wulff value is the standard deviation of the surface energies, and in {nb} the "
                 "Boltzmann value is.")
    L += ["", "The authors' code (fairchem OCx `compute_comp_stats`) falls back to the mean "
          "energy when no Wulff facet fractions or cleavage energies are available, but its "
          "loop over min/mean/median/max/std leaves the fallback variable holding the standard "
          "deviation. The code is unchanged on fairchem's main branch. Corrected values use the "
          "mean, as intended.", ""]

    # ---- primary
    a, b = PRIMARY
    d, lo, hi = paired_delta(P, "HER", V, a, b, seed=seed)
    ra, rb = _row(m, "HER", V, "loco", *a), _row(m, "HER", V, "loco", *b)
    verdict = ("**Adsorption energies add predictive value**: the interval lies below zero."
               if hi < 0 else
               "**No detectable benefit from adsorption energies**: the interval includes zero. "
               f"The data rule out an improvement larger than {-lo:.3f} V."
               if lo < 0 else
               "**Adsorption energies make predictions worse**: the interval lies above zero.")
    L += ["## Primary test (fixed in advance)", "",
          "HER cathode potential, ridge regression, leave-one-system-out:", "",
          *(f"- {name}: MAE {r.mae:.3f} V ({r.mae_lo:.3f}–{r.mae_hi:.3f}), R² {r.r2:+.2f}"
            for name, r in (("elemental + surf", ra), ("elemental", rb))),
          f"- ΔMAE = {_ci(d, lo, hi, digits=4)} V", "", verdict, ""]
    sens = primary_sensitivity(P, seed)
    L += ["How fragile the verdict is (checks added after the plan; the rule is unchanged):", "",
          f"- Upper bound under {sens['n_seeds']} other bootstrap seeds: {sens['hi_min']:+.4f} to "
          f"{sens['hi_max']:+.4f} V; below zero in {sens['hi_below_zero']} of {sens['n_seeds']}.",
          f"- Sign-flip permutation test over systems: p = {sens['p_one_sided']:.3f} one-sided "
          f"(the planned direction), {sens['p_two_sided']:.3f} two-sided.",
          f"- {sens['systems_helped']} of {sens['n_systems']} systems are predicted better. "
          f"Without the one helped most ({sens['top_system']}), ΔMAE = "
          f"{sens['delta_without_top']:+.4f} V.", ""]

    # ---- exploratory HER
    L += ["## Exploratory: HER (no claims)", "",
          "| Features | Model | MAE (95% CI) | R² | r² | ρ |", "|---|---|---|---|---|---|"]
    for f, mod in [("none", "mean"), ("composition", "ridge"),
                   *[(f, mm) for mm in ("ridge", "rf", "gp")
                     for f in ("elemental", "surf", "elemental+surf")],
                   ("surf@xrf", "ridge"), ("elemental+surf@xrf", "ridge")]:
        r = _row(m, "HER", V, "loco", f, mod)
        if r is not None:
            L.append(f"| {f if f != 'none' else 'training mean'} | {mod if mod != 'mean' else '–'} "
                     f"| {r.mae:.3f} ({r.mae_lo:.3f}–{r.mae_hi:.3f}) | {r.r2:+.2f} "
                     f"| {r.r2_pearson:.2f} | {r.spearman:+.2f} |")
    L += ["", "Paired differences in MAE, V (negative = first model better):", ""]
    loco = m[(m.reaction == "HER") & (m.cv == "loco")
             & m.features.isin(["composition", "elemental"])]
    best_plain = tuple(loco.sort_values("mae").iloc[0][["features", "model"]])
    for x, y_ in ((("elemental+surf", "ridge"), best_plain),
                  (("surf", "ridge"), ("elemental", "ridge")),
                  (("elemental+surf", "rf"), ("elemental", "rf")),
                  (("elemental+surf", "gp"), ("elemental", "gp")),
                  (("elemental+surf", "ridge"), ("composition", "ridge")),
                  (("elemental+surf@xrf", "ridge"), ("elemental+surf", "ridge"))):
        if _row(m, "HER", V, "loco", *x) is None or _row(m, "HER", V, "loco", *y_) is None:
            continue
        dd = paired_delta(P, "HER", V, x, y_, seed=seed)
        note = " (the best model without adsorption energies)" if y_ == best_plain else ""
        L.append(f"- {x[0]} + {x[1]} vs {y_[0]} + {y_[1]}{note}: {_ci(*dd)}")
    fa, k = _top10(P, *a)
    fb, _ = _top10(P, *b)
    L += ["", f"Most active 10% of samples placed in the model's own top 10%: elemental + surf "
          f"{fa}/{k}, elemental {fb}/{k} (ridge).", ""]

    # ---- published vs corrected
    L += ["### Published vs corrected Wulff and Boltzmann aggregates (linear, as in the paper)", "",
          "| Features | LOCO MAE | LOCO R² | LOCO r² | Paper LOCO r² | LOO r² | Paper LOO r² |",
          "|---|---|---|---|---|---|---|"]
    for f in ("ads_mean", "ads_wulff", "fixed_wulff", "ads_boltz", "fixed_boltz",
              "ads_mean+elemental", "ads_wulff+elemental", "fixed_wulff+elemental",
              "ads_boltz+elemental", "fixed_boltz+elemental"):
        r, o = _row(m, "HER", V, "loco", f, "linear"), _row(m, "HER", V, "loo", f, "linear")
        if r is None:
            continue
        L.append(f"| {f} | {r.mae:.3f} | {r.r2:+.2f} | {r.r2_pearson:.2f} "
                 f"| {base._paper(V, f, 'linear', 'loco')} "
                 f"| {'' if o is None else f'{o.r2_pearson:.2f}'} "
                 f"| {base._paper(V, f, 'linear', 'loo')} |")
    L.append("")

    # ---- CO2RR
    co2 = m[m.reaction == "CO2R"]
    if not co2.empty:
        targets = list(dict.fromkeys(co2.target))
        L += ["## Exploratory: CO2RR (random forest, no claims)", "",
              "| Features | " + " | ".join(f"{t} R²" for t in targets) + " |",
              "|---|" + "---|" * len(targets)]
        for f in ("none", "elemental", "surf", "elemental+surf", "ads_boltz+elemental",
                  "fixed_boltz+elemental"):
            mod = "mean" if f == "none" else "rf"
            cells = [_row(m, "CO2R", t, "loco", f, mod) for t in targets]
            L.append(f"| {f if f != 'none' else 'training mean'} | "
                     + " | ".join("" if c is None else f"{c.r2:+.2f}" for c in cells) + " |")
        L += ["", "Paired MAE differences, elemental + surf vs elemental (target units):", ""]
        for t in targets:
            if _row(m, "CO2R", t, "loco", "elemental+surf", "rf") is None:
                continue
            dd = paired_delta(P, "CO2R", t, ("elemental+surf", "rf"), ("elemental", "rf"),
                              seed=seed)
            L.append(f"- {t} ({base.UNITS[t]}): {_ci(*dd, digits=2)}")
        L += ["", "Leave-one-sample-out, the paper's Table 2 model with published vs corrected "
              "Boltzmann values:", "", "| Target | Published r² | Corrected r² | Paper r² |",
              "|---|---|---|---|"]
        for t in targets:
            pu = _row(m, "CO2R", t, "loo", "ads_boltz+elemental", "rf")
            co = _row(m, "CO2R", t, "loo", "fixed_boltz+elemental", "rf")
            if pu is not None and co is not None:
                L.append(f"| {t} | {pu.r2_pearson:.2f} | {co.r2_pearson:.2f} "
                         f"| {base._paper(t, 'ads_boltz+elemental', 'rf', 'loo')} |")
        L.append("")

    # ---- calibration
    if not s.calibration.empty:
        L += ["## Exploratory: are the Gaussian process's uncertainties honest?", "",
              "Share of held-out samples inside the central predictive interval "
              "(leave-one-system-out, HER):", "",
              "| Features | " + " | ".join(f"{int(lv * 100)}% interval" for lv in COVERAGE_LEVELS)
              + " | RMSE | RMS predicted SD |", "|---|" + "---|" * (len(COVERAGE_LEVELS) + 2)]
        for _, r in s.calibration.iterrows():
            L.append(f"| {r.features} | " + " | ".join(f"{r[f'cover_{int(lv * 100)}']:.0%}"
                                                        for lv in COVERAGE_LEVELS)
                     + f" | {r.rmse:.3f} | {r.rms_sd:.3f} |")
        L.append("")

    # ---- learning curve
    curve = s.curve if "model" in s.curve else s.curve.assign(model="ridge")
    L += ["## Exploratory: learning curve (HER)", "",
          "Each held-out system is predicted from a random subset of the other systems "
          f"({curve.rep.max() + 1} subsets per size, the same subsets for both feature sets and "
          "both models). MAE in V, mean over subsets (range):", ""]
    for model, cm in curve.groupby("model", sort=False):
        c = cm.groupby(["n_systems", "features"]).mae.agg(["mean", "min", "max"]).reset_index()
        wide = cm.pivot_table(index=["n_systems", "rep"], columns="features", values="mae")
        wins = (wide["elemental+surf"] < wide["elemental"]).groupby("n_systems").agg(
            ["sum", "size"])
        L += [f"{model}:", "",
              "| Training systems | elemental | elemental + surf | elemental + surf better in |",
              "|---|---|---|---|"]
        for n in sorted(c.n_systems.unique()):
            cells = []
            for f in ("elemental", "elemental+surf"):
                r = c[(c.n_systems == n) & (c.features == f)].iloc[0]
                cells.append(f"{r['mean']:.3f}" + ("" if r['min'] == r['max']
                                                   else f" ({r['min']:.3f}–{r['max']:.3f})"))
            w = wins.loc[n]
            L.append(f"| {n} | " + " | ".join(cells) + f" | {w['sum']} of {w['size']} |")
        L.append("")
    if curve.model.nunique() > 1:
        L += ["Best model with adsorption energies vs best without, on the same subsets (each "
              "chosen by its mean MAE at that size, among the models above, so slightly "
              "optimistic for both):", "",
              "| Training systems | with (model, MAE) | without (model, MAE) | Δ "
              "| with better in |",
              "|---|---|---|---|---|"]
        w = curve.pivot_table(index=["n_systems", "rep"], columns=["model", "features"],
                              values="mae")
        on, off = (w.xs(f, axis=1, level=1) for f in ("elemental+surf", "elemental"))
        for n in sorted(curve.n_systems.unique()):
            mon, moff = on.loc[n].mean(), off.loc[n].mean()
            bon, boff = mon.idxmin(), moff.idxmin()
            d = on.loc[n][bon] - off.loc[n][boff]
            L.append(f"| {n} | {bon}, {mon[bon]:.3f} | {boff}, {moff[boff]:.3f} "
                     f"| {d.mean():+.3f} | {(d < 0).sum()} of {len(d)} |")
        L.append("")

    n_warn = int((her.verdict == WARN).sum())
    L += ["## Files", "",
          "- `metrics.csv`, `predictions.csv`: every model, out-of-fold",
          "- `calibration.csv`, `learning_curve.csv`",
          f"- `audit.md`, `audit.jsonl`: per-record checks ({n_warn} HER records carry a warning)",
          ""]
    (out / "report.md").write_text("\n".join(L))
