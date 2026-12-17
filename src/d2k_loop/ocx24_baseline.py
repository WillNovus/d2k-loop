"""Milestone M1: predict OCx24 experimental outcomes from computed descriptors.

Question: do adsorption energies computed for clean surfaces predict what
the lab measured, better than composition alone?

Data: the authors' processed tables (179 targets: 100 spark-ablation and 79
chemical-reduction samples over 45 chemical systems), each joined to
adsorption energies of the computed composition nearest its XRF
composition. Every record goes through `check_ocx24_record` first; FAIL
records never become labels.

Feature sets (from the XRF composition or from the computed descriptors):
  composition   element fractions (XRF)
  elemental     composition-weighted means of six elemental properties
                (the paper's Matminer set)
  ads_<agg>     adsorption energies aggregated over surfaces by mean, Wulff
                area or Boltzmann weight; H and OH for HER, all six
                adsorbates for CO2RR
  ads_<agg>+elemental

Models: training-mean baseline, linear regression (the paper's HER model),
ridge regression (penalty chosen inside each training fold), random forest
(the paper's CO2RR model), Gaussian process (d2k-loop's small-data default).

Scaling: features are standardized, except composition fractions, which are
already on a common 0-1 scale. Standardizing them is harmful under LOCO: Hg
appears in training only at 0.1-1.6 at.%, so standardizing turns a 60% Hg
test sample into a point ~100 standard deviations out.

Validation:
  loco  leave one chemical system out (all Au-Cu samples held out together);
        the honest test for proposing materials not yet made. Headline.
  loo   leave one sample out; reported to compare with the paper. Optimistic:
        samples from the same system, often with identical descriptors,
        stay in training.

Metrics: MAE, RMSE, R^2 (1 - SSE/SST, can be negative), r^2 (squared Pearson
correlation of predicted vs measured: what the paper reports as R^2, blind
to bias and scale), Spearman rank correlation. 95% intervals come from
resampling chemical systems.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from d2k_loop.data.ocx24 import ADSORBATES, AGGREGATIONS, CO2R_FE, load_processed
from d2k_loop.descriptors.composition import OCX24_PROPERTIES, elemental_features
from d2k_loop.verify.audit import FAIL, WARN, AuditLog
from d2k_loop.verify.checks import Thresholds, check_ocx24_record

TARGETS = {"HER": ("voltage_she",), "CO2R": ("H2_pr", "fe_h2", "fe_co", "fe_liquid")}
UNITS = {"voltage_she": "V vs SHE", "H2_pr": "nmol/cm²/s", "fe_h2": "%", "fe_co": "%",
         "fe_liquid": "%"}
SCALE = {"H2_pr": 1e9}  # mol/cm²/s -> nmol/cm²/s, the paper's unit
ADSORBATES_FOR = {"HER": ("H", "OH"), "CO2R": ADSORBATES}
FEATURE_SETS = ("composition", "elemental", *(f"ads_{g}" for g in AGGREGATIONS),
                *(f"ads_{g}+elemental" for g in AGGREGATIONS))
MODELS = ("linear", "ridge", "rf", "gp")
CVS = ("loco", "loo")
HEADLINE = ("HER", "voltage_she", "ads_mean", "linear")  # the paper's HER model, fixed a priori
PAPER_MODEL = {"HER": "linear", "CO2R": "rf"}


def default_grid(reaction: str, cv: str) -> list[tuple[str, str]]:
    """(features, model) pairs run by default; the training mean is always added.

    HER, LOCO: every feature set with every model (the headline comparison).
    CO2RR, LOCO: every feature set with the paper's random forest.
    LOO (comparison with the paper only): the paper's model; for CO2RR only
    with its best feature set (Boltzmann adsorption + elemental).
    """
    if cv == "loco":
        models = MODELS if reaction == "HER" else (PAPER_MODEL[reaction],)
        return [(f, m) for f in FEATURE_SETS for m in models]
    fsets = FEATURE_SETS if reaction == "HER" else ("ads_boltz+elemental",)
    return [(f, PAPER_MODEL[reaction]) for f in fsets]

# Abed et al. 2024, Tables 1 and 2: (r^2 as squared Pearson, MAE or None) per CV.
# HER uses a linear model, CO2RR a random forest.
PAPER = {
    ("voltage_she", "ads_mean", "linear"): {"loo": (0.61, 0.08), "loco": (0.59, 0.08)},
    ("voltage_she", "ads_wulff", "linear"): {"loo": (0.44, None), "loco": (0.41, None)},
    ("voltage_she", "ads_boltz", "linear"): {"loo": (0.26, None), "loco": (0.21, None)},
    ("voltage_she", "elemental", "linear"): {"loo": (0.58, None), "loco": (0.52, None)},
    ("voltage_she", "ads_mean+elemental", "linear"): {"loo": (0.63, None), "loco": (0.59, None)},
    ("voltage_she", "ads_wulff+elemental", "linear"): {"loo": (0.59, None), "loco": (0.54, None)},
    ("voltage_she", "ads_boltz+elemental", "linear"): {"loo": (0.59, None), "loco": (0.54, None)},
    ("H2_pr", "ads_mean", "rf"): {"loo": (0.29, None), "loco": (0.05, None)},
    ("H2_pr", "ads_wulff", "rf"): {"loo": (0.03, None), "loco": (0.00, None)},
    ("H2_pr", "ads_boltz", "rf"): {"loo": (0.10, None), "loco": (0.00, None)},
    ("H2_pr", "elemental", "rf"): {"loo": (0.39, None), "loco": (0.10, None)},
    ("H2_pr", "ads_mean+elemental", "rf"): {"loo": (0.46, None), "loco": (0.21, None)},
    ("H2_pr", "ads_wulff+elemental", "rf"): {"loo": (0.34, None), "loco": (0.16, None)},
    ("H2_pr", "ads_boltz+elemental", "rf"): {"loo": (0.46, 87.82), "loco": (0.22, 112.67)},
    ("fe_h2", "ads_boltz+elemental", "rf"): {"loo": (0.48, 11.99), "loco": (0.17, 16.22)},
    ("fe_co", "ads_boltz+elemental", "rf"): {"loo": (0.55, 10.26), "loco": (0.10, 14.96)},
    ("fe_liquid", "ads_boltz+elemental", "rf"): {"loo": (0.41, 7.30), "loco": (0.22, 9.06)},
}


# --------------------------------------------------------------------------- data

def verify(df: pd.DataFrame, reaction: str, log: AuditLog,
           thr: Thresholds | None = None) -> pd.Series:
    """Run the record checks; return a per-row verdict (PASS/WARN/FAIL)."""
    ecols = [f"{a}_{g}_energy" for a in ADSORBATES_FOR[reaction] for g in AGGREGATIONS]
    verdicts = []
    for _, r in df.iterrows():
        subject = f"{reaction}:{r['sample id']}"
        check_ocx24_record(
            log, subject,
            targets={t: float(r[t]) for t in TARGETS[reaction]},
            descriptors={c: float(r[c]) for c in ecols},
            xrf=r["xrf"], comp_desc=r["comp_desc"], target_comp=r["target"],
            fe_total_pct=float(sum(r[c] for c in CO2R_FE)) if reaction == "CO2R" else None,
            thr=thr)
        verdicts.append(log.verdict(subject))
    return pd.Series(verdicts, index=df.index, name="verdict")


def build_features(df: pd.DataFrame, feature_set: str, reaction: str) -> pd.DataFrame:
    parts = []
    for part in feature_set.split("+"):
        if part == "composition":
            els = sorted({e for c in df["xrf"] for e in c.elements})
            parts.append(pd.DataFrame([c.normalized().vector(els) for c in df["xrf"]],
                                      columns=[f"x_{e}" for e in els], index=df.index))
        elif part == "elemental":
            parts.append(pd.DataFrame([elemental_features(c, OCX24_PROPERTIES, spread=False)
                                       for c in df["xrf"]], index=df.index))
        elif part.startswith("ads_") and part[4:] in AGGREGATIONS:
            parts.append(df[[f"{a}_{part[4:]}_energy" for a in ADSORBATES_FOR[reaction]]])
        elif part == "none":
            parts.append(pd.DataFrame({"const": np.zeros(len(df))}, index=df.index))
        else:
            raise ValueError(f"unknown feature set part {part!r}")
    return pd.concat(parts, axis=1)


def target_values(df: pd.DataFrame, target: str) -> np.ndarray:
    return df[target].to_numpy(float) * SCALE.get(target, 1.0)


# --------------------------------------------------------------------------- models

def make_model(name: str, seed: int = 0, scale: bool = True):
    """Estimator for `name`; `scale` puts a StandardScaler in front."""
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "linear":
        est = LinearRegression()
    elif name == "ridge":
        est = RidgeCV(alphas=np.logspace(-4, 2, 13))
    elif name == "rf":
        est = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
    elif name == "gp":
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5)
                  + WhiteKernel(0.1, (1e-6, 1e1)))
        est = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1,
                                       random_state=seed)
    else:
        raise ValueError(f"unknown model {name!r}")
    return make_pipeline(StandardScaler(), est) if scale else est


def scales(feature_set: str) -> bool:
    """Standardize every feature set except raw composition fractions."""
    return feature_set != "composition"


def cv_folds(df: pd.DataFrame, cv: str) -> list[np.ndarray]:
    """Test-index arrays. loco: one fold per chemical system; loo: one per sample."""
    if cv == "loco":
        return [np.flatnonzero(df["system"].to_numpy() == s) for s in sorted(df["system"].unique())]
    if cv == "loo":
        return [np.array([i]) for i in range(len(df))]
    raise ValueError(f"unknown cv {cv!r}")


def _fit_predict(model: str, X: np.ndarray, y: np.ndarray, test: np.ndarray, seed: int,
                 scale: bool):
    train = np.setdiff1d(np.arange(len(y)), test)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est = make_model(model, seed, scale).fit(X[train], y[train])
    return test, est.predict(X[test])


def out_of_fold(X: np.ndarray, y: np.ndarray, folds: list[np.ndarray], model: str,
                seed: int = 0, n_jobs: int = -1, scale: bool = True) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for test, p in Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(model, X, y, t, seed, scale)
                                           for t in folds):
        pred[test] = p
    return pred


# --------------------------------------------------------------------------- metrics

def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    sst = float(np.sum((y - y.mean()) ** 2))
    r = np.corrcoef(y, p)[0, 1] if np.std(p) > 0 else 0.0
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": 1 - float(np.sum(err ** 2)) / sst, "pearson_r": float(r),
            "r2_pearson": float(r ** 2),
            "spearman": float(spearmanr(y, p).statistic) if np.std(p) > 0 else 0.0}


def group_bootstrap(groups: np.ndarray, stat, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of stat(index array) over resampled chemical systems."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = [stat(np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))]))
            for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------- noise floor

def her_replicate_noise(root: Path, processed: pd.DataFrame) -> dict[str, float] | None:
    """Pooled SD between replicate HER measurements of one sample, in V vs SHE.

    The raw table has full-cell voltage; the processed `voltage_she` is an
    exact linear map of it, so the SD is rescaled by that map's slope.
    """
    path = root / "experimental_data" / "ExpDataDump_241113_clean.csv"
    if not path.exists():
        return None
    slope, icpt = np.polyfit(processed["voltage"], processed["voltage_she"], 1)
    if np.max(np.abs(processed["voltage_she"] - (slope * processed["voltage"] + icpt))) > 1e-6:
        return None  # not a linear map: skip rather than guess
    raw = pd.read_csv(path)
    h = raw[raw["reaction"] == "HER"].copy()
    h["base"] = h["sample id"].str.replace(r"_rep\d+$", "", regex=True)
    counts = h.groupby("base")["voltage"].transform("size")
    h = h[counts > 1]
    resid = h["voltage"] - h.groupby("base")["voltage"].transform("mean")
    dof = len(h) - h["base"].nunique()
    sd = float(np.sqrt((resid ** 2).sum() / dof)) * abs(slope)
    return {"sd_V": sd, "n_samples": int(h["base"].nunique()), "n_measurements": len(h),
            "target_sd_V": float(processed["voltage_she"].std())}


# --------------------------------------------------------------------------- run

@dataclass
class Result:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    data: dict[str, pd.DataFrame]
    log: AuditLog
    noise: dict | None


def _prepare(root: Path, reactions, log: AuditLog) -> tuple[dict[str, pd.DataFrame], dict | None]:
    """Load and verify each reaction's table; keep only records that did not FAIL."""
    data, noise = {}, None
    for reaction in reactions:
        df = load_processed(root, reaction)
        df["verdict"] = verify(df, reaction, log)
        if reaction == "HER":
            noise = her_replicate_noise(root, df)
        data[reaction] = df[df["verdict"] != FAIL].reset_index(drop=True)
    return data, noise


def rewrite_report(root: str | Path = "data/raw/ocx24",
                   out: str | Path = "results/ocx24") -> Result:
    """Rebuild report.md and the audit from a finished run's metrics.csv and
    predictions.csv, without refitting anything."""
    out = Path(out)
    m = pd.read_csv(out / "metrics.csv")
    preds = pd.read_csv(out / "predictions.csv")
    log = AuditLog()
    data, noise = _prepare(Path(root), tuple(m.reaction.unique()), log)
    res = Result(m, preds, data, log, noise)
    write_outputs(res, out)
    return res


def run(root: str | Path = "data/raw/ocx24", out: str | Path | None = "results/ocx24",
        reactions: tuple[str, ...] = ("HER", "CO2R"), cvs: tuple[str, ...] = CVS,
        feature_sets: tuple[str, ...] | None = None, models: tuple[str, ...] | None = None,
        seed: int = 0, n_jobs: int = -1, log_fn=print) -> Result:
    root = Path(root)
    log = AuditLog()
    rows, preds = [], []
    data, noise = _prepare(root, reactions, log)
    for reaction in reactions:
        df = data[reaction]
        groups = df["system"].to_numpy()
        for target in TARGETS[reaction]:
            y = target_values(df, target)
            for cv in cvs:
                folds = cv_folds(df, cv)
                if feature_sets is None and models is None:
                    grid = default_grid(reaction, cv)
                else:
                    grid = [(f, m) for f in (feature_sets or FEATURE_SETS)
                            for m in (models or MODELS)]
                for fset, model in [("none", "mean"), *grid]:
                    t0 = time.time()
                    X = build_features(df, fset, reaction).to_numpy(float)
                    p = out_of_fold(X, y, folds, model, seed, n_jobs, scale=scales(fset))
                    m = metrics(y, p)
                    ae = np.abs(p - y)
                    lo, hi = group_bootstrap(groups, lambda i, ae=ae: ae[i].mean(), seed=seed)
                    rows.append({"reaction": reaction, "target": target, "cv": cv,
                                 "features": fset, "model": model, "n": len(y),
                                 **m, "mae_lo": lo, "mae_hi": hi,
                                 "seconds": round(time.time() - t0, 2)})
                    preds.append(pd.DataFrame({
                        "reaction": reaction, "target": target, "cv": cv, "features": fset,
                        "model": model, "sample_id": df["sample id"], "system": df["system"],
                        "source": df["source"], "verdict": df["verdict"], "y": y, "pred": p}))
                    log_fn(f"{reaction:4s} {target:11s} {cv:4s} {fset:20s} {model:6s} "
                           f"MAE={m['mae']:.4g} R2={m['r2']:+.2f} r2={m['r2_pearson']:.2f}")
    res = Result(pd.DataFrame(rows), pd.concat(preds, ignore_index=True), data, log, noise)
    if out is not None:
        write_outputs(res, Path(out))
    return res


# --------------------------------------------------------------------------- report

def _fmt(x: float, unit: str) -> str:
    return f"{x:.3f}" if unit == "V vs SHE" else f"{x:.1f}"


def _paper(target: str, fset: str, model: str, cv: str) -> str:
    ref = PAPER.get((target, fset, model), {}).get(cv)
    if ref is None:
        return ""
    r2, mae = ref
    return f"{r2:.2f}" + (f" ({mae:g})" if mae is not None else "")


def _r2p(r) -> str:
    """Squared Pearson r, marked when the correlation is negative."""
    return f"{r.r2_pearson:.2f}" + (" (r<0)" if r.pearson_r < 0 else "")


def _her_table(m: pd.DataFrame, unit: str) -> list[str]:
    lines = ["| Features | Model | MAE (95% CI) | R² | r² | ρ | Paper r² (MAE) "
             "| LOO MAE | LOO r² | Paper LOO r² (MAE) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    loco = m[m.cv == "loco"].set_index(["features", "model"])
    loo = m[m.cv == "loo"].set_index(["features", "model"])
    for key, r in loco.iterrows():
        fset, model = key
        o = loo.loc[key] if key in loo.index else None
        b = "**" if key == HEADLINE[2:] else ""
        lines.append(
            f"| {b}{fset if fset != 'none' else 'training mean'}{b} "
            f"| {b}{model if model != 'mean' else '–'}{b} "
            f"| {_fmt(r.mae, unit)} ({_fmt(r.mae_lo, unit)}–{_fmt(r.mae_hi, unit)}) "
            f"| {r.r2:+.2f} | {_r2p(r)} | {r.spearman:+.2f} "
            f"| {_paper('voltage_she', fset, model, 'loco')} "
            f"| {'' if o is None else _fmt(o.mae, unit)} | {'' if o is None else _r2p(o)} "
            f"| {_paper('voltage_she', fset, model, 'loo')} |")
    return lines


def _co2r_table(m: pd.DataFrame) -> list[str]:
    """LOCO R² and r² per target for the paper's random forest."""
    loco = m[(m.cv == "loco") & m.model.isin(["rf", "mean"])]
    targets = list(dict.fromkeys(loco.target))
    lines = ["| Features (random forest) | "
             + " | ".join(f"{t} R² / r² (paper r²)" for t in targets) + " |",
             "|---|" + "---|" * len(targets)]
    for fset in dict.fromkeys(loco.features):
        cells = []
        for t in targets:
            r = loco[(loco.target == t) & (loco.features == fset)].iloc[0]
            p = PAPER.get((t, fset, "rf"), {}).get("loco")
            cells.append(f"{r.r2:+.2f} / {_r2p(r)}" + (f" ({p[0]:.2f})" if p else ""))
        name = fset if fset != "none" else "training mean"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    loo = m[(m.cv == "loo") & (m.model == "rf")]
    if not loo.empty:
        lines += ["", "Leave-one-sample-out, ads_boltz+elemental (the paper's Table 2 model):", "",
                  "| Target | MAE | R² | r² | Paper r² (MAE) |", "|---|---|---|---|---|"]
        for _, r in loo.iterrows():
            lines.append(f"| {r.target} | {r.mae:.1f} | {r.r2:+.2f} | {_r2p(r)} "
                         f"| {_paper(r.target, r.features, 'rf', 'loo')} |")
    return lines


def _failure_analysis(res: Result) -> list[str]:
    reaction, target, fset, model = HEADLINE
    p = res.predictions
    d = p[(p.reaction == reaction) & (p.target == target) & (p.features == fset)
          & (p.model == model) & (p.cv == "loco")].copy()
    if d.empty:
        return []
    df = res.data[reaction].set_index("sample id")
    d["abs_err"] = (d.pred - d.y).abs()
    d["gap"] = d.sample_id.map(df["desc_comp_gap"])
    d["n_el"] = d.sample_id.map(df["n_elements"])
    lines = [f"Model: {fset} + {model}, leave-one-system-out. MAE in V.", ""]
    by = []
    for col, label in (("source", "Synthesis"), ("n_el", "Elements"), ("verdict", "Check")):
        g = d.groupby(col)["abs_err"].agg(["size", "mean"])
        by.append(f"- {label}: " + ", ".join(f"{k} {v['mean']:.3f} (n={int(v['size'])})"
                                             for k, v in g.iterrows()))
    if d.gap.nunique() > 1:
        rho = spearmanr(d.gap, d.abs_err).statistic
        by.append(f"- Error vs XRF-to-descriptor composition gap: Spearman ρ = {rho:+.2f}")
    bias = (d.pred - d.y).mean()
    by.append(f"- Mean signed error {bias:+.3f} V; predictions span "
              f"{d.pred.min():.2f} to {d.pred.max():.2f} V against measured "
              f"{d.y.min():.2f} to {d.y.max():.2f} V")
    lines += by + ["", "Worst chemical systems (held out together):", "",
                   "| System | n | Measured mean | Predicted mean | MAE |", "|---|---|---|---|---|"]
    s = d.groupby("system").agg(n=("y", "size"), y=("y", "mean"), pred=("pred", "mean"),
                                mae=("abs_err", "mean")).sort_values("mae", ascending=False)
    for sysname, r in s.head(8).iterrows():
        lines.append(f"| {sysname} | {int(r.n)} | {r.y:.3f} | {r.pred:.3f} | {r.mae:.3f} |")
    return lines


def _screening(res: Result) -> tuple[list[str], tuple[int, int] | None]:
    """Does the model find the most active samples? Top 10% by measured potential."""
    p = res.predictions
    her = p[(p.reaction == "HER") & (p.cv == "loco")]
    lines = ["| Features | Model | Top-10% found | Error on the top 10% "
             "| Slope (pred vs measured) |", "|---|---|---|---|---|"]
    head = None
    for fset, model in (HEADLINE[2:], ("elemental", "gp"), ("composition", "gp"),
                        ("none", "mean")):
        d = her[(her.features == fset) & (her.model == model)]
        if d.empty:
            continue
        k = max(1, round(0.1 * len(d)))
        top = d.nlargest(k, "y")  # least negative potential = most active
        found = len(set(top.sample_id) & set(d.nlargest(k, "pred").sample_id))
        if (fset, model) == HEADLINE[2:]:
            head = (found, k)
        slope = np.polyfit(d.y, d.pred, 1)[0]
        name = fset if fset != "none" else "training mean"
        lines.append(f"| {name} | {model if model != 'mean' else '–'} | {found}/{k} "
                     f"| {(top.pred - top.y).mean():+.3f} V | {slope:.2f} |")
    return lines, head


def _paired_delta(res: Result, a: tuple[str, str],
                  b: tuple[str, str]) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) on HER LOCO, with a system-resampled 95% interval."""
    p = res.predictions
    sel = (p.reaction == "HER") & (p.cv == "loco")
    pa = p[sel & (p.features == a[0]) & (p.model == a[1])].reset_index(drop=True)
    pb = p[sel & (p.features == b[0]) & (p.model == b[1])].reset_index(drop=True)
    ea, eb = (pa.pred - pa.y).abs().to_numpy(), (pb.pred - pb.y).abs().to_numpy()
    lo, hi = group_bootstrap(pa.system.to_numpy(), lambda i: ea[i].mean() - eb[i].mean())
    return float(ea.mean() - eb.mean()), lo, hi


def write_outputs(res: Result, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res.metrics.to_csv(out / "metrics.csv", index=False)
    res.predictions.to_csv(out / "predictions.csv", index=False)
    res.log.write(out)
    m = res.metrics
    L = ["# OCx24 baseline: computed descriptors → experimental outcomes", "",
         "Data: OCx24 processed tables (Abed et al., arXiv:2411.11783, CC-BY-4.0), fetched "
         "with `d2k ocx24-fetch`. Validation is leave-one-chemical-system-out (LOCO) unless "
         "stated. R² is 1 − SSE/SST; r² is the squared Pearson correlation, which is what "
         "the paper reports as R². Intervals resample chemical systems.", ""]

    L += ["## Data and checks", ""]
    for reaction, df in res.data.items():
        n_total = sum(1 for s in {r["subject"] for r in res.log.records}
                      if s.startswith(reaction + ":"))
        warn = df[df.verdict == WARN]
        L.append(f"- **{reaction}**: {n_total} records, {n_total - len(df)} failed checks and "
                 f"were excluded, {len(warn)} kept with a warning; {len(df)} labels from "
                 f"{df.system.nunique()} chemical systems "
                 f"({(df.source == 'vsp').sum()} spark ablation, "
                 f"{(df.source == 'uoft').sum()} chemical reduction).")
    L += ["- Warnings are listed in `audit.md`. The main one: for a few samples the "
          "computed composition nearest the XRF measurement is far from it, so their "
          "descriptors describe a different alloy.", ""]
    if res.noise:
        n = res.noise
        max_r2 = 1 - (n["sd_V"] / n["target_sd_V"]) ** 2
        L += ["## Noise floor (HER)", "",
              f"Replicate measurements of the same sample differ by SD {n['sd_V']:.3f} V vs SHE "
              f"({n['n_measurements']} measurements of {n['n_samples']} samples), against a "
              f"spread of {n['target_sd_V']:.3f} V across targets. Even if every label were a "
              f"single measurement (they average one to three), a perfect model would reach "
              f"R² ≈ {max_r2:.2f} and MAE ≈ {n['sd_V'] * np.sqrt(2 / np.pi):.3f} V. Errors "
              "well above that come from what the features miss, not from label noise.", ""]

    if (m.reaction == "HER").any():
        her = m[m.reaction == "HER"]
        L += ["## HER: cathode potential at 50 mA/cm² (V vs SHE)", "",
              "The authors estimate it from the measured full-cell voltage with a fixed "
              "calibration (a linear map); less negative is more active.", "",
              "Columns up to the first paper column: leave-one-system-out. Bold: the paper's "
              f"model, fixed before looking at results ({HEADLINE[2]} adsorption energies of "
              "H and OH, linear). Paper values from Tables 1 and 2.", ""]
        L += _her_table(her, UNITS["voltage_she"]) + [""]
        base = her[(her.cv == "loco") & (her.model == "mean")]
        if not base.empty and base.iloc[0].pearson_r < 0:
            loo_base = her[(her.cv == "loo") & (her.model == "mean")]
            loo_note = (f" (r² = {loo_base.iloc[0].r2_pearson:.2f} under LOO, where the "
                        "held-out sample shifts the mean exactly)" if not loo_base.empty else "")
            L += [f"The training mean has r² = {base.iloc[0].r2_pearson:.2f}{loo_note} while "
                  "carrying no information: holding out low voltages raises the mean of the "
                  "rest, so its predictions run opposite to the truth. Squared correlation "
                  "rewards that, so R² (1 − SSE/SST) is the measure to compare models by.", ""]
        ols = res.predictions
        ols = ols[(ols.reaction == "HER") & (ols.cv == "loco") & (ols.features == "composition")
                  & (ols.model == "linear")]
        if not ols.empty:
            worst = ols.assign(e=(ols.pred - ols.y).abs()).groupby("system")[["e", "pred"]].mean()
            w = worst.e.idxmax()
            if worst.e.max() > 0.5:
                df = res.data["HER"]
                rest = df[df.system != w]
                peak = {e: max((c.normalized().fractions.get(e, 0.0) for c in rest.xrf),
                               default=0.0) for e in w.split("-")}
                el = min(peak, key=peak.get)
                L += [f"Composition + plain least squares fails: with {w} held out, {el} "
                      f"appears in training at no more than {100 * peak[el]:.1f} at.%, so its "
                      "coefficient is unconstrained and the held-out samples are predicted at "
                      f"{worst.loc[w, 'pred']:.1f} V. Ridge is the fair linear composition "
                      "baseline.", ""]
        best = her[her.cv == "loco"].sort_values("mae").iloc[0]
        base = her[(her.cv == "loco") & (her.model == "mean")].iloc[0]
        L += [f"Training-mean baseline LOCO MAE: {base.mae:.3f} V. Lowest LOCO MAE in the "
              f"grid: {best.features} + {best.model}, {best.mae:.3f} V (chosen after seeing "
              "results, so optimistic).", ""]
        if ("ads_mean", "linear") in set(zip(her.features, her.model, strict=True)):
            L += ["Paired differences in LOCO MAE between the paper's model and models that "
                  "use no adsorption energies (negative = adsorption model better):", ""]
            for b in (("none", "mean"), ("composition", "ridge"), ("composition", "gp"),
                      ("elemental", "ridge"), ("elemental", "gp")):
                if b in set(zip(her.features, her.model, strict=True)):
                    d, lo, hi = _paired_delta(res, ("ads_mean", "linear"), b)
                    L.append(f"- vs {b[0]} + {b[1]}: {d:+.3f} V (95% CI {lo:+.3f} to {hi:+.3f})")
            L.append("")
        L += ["### Where it fails", ""] + _failure_analysis(res) + [""]
        L += ["### Can it find the best catalysts?", "",
              "The most active 10% of samples (least negative potential), out-of-fold:", ""]
        lines, head = _screening(res)
        L += lines + [""]
        if head:
            L += [f"A slope below 1 means the model compresses the range, and a negative error "
                  f"on the top 10% means it under-rates the best samples. The paper's model "
                  f"puts {head[0]} of the {head[1]} most active samples in its own top 10%.", ""]

    if (m.reaction == "CO2R").any():
        L += ["## CO2RR at 3.3 V cell voltage (LOCO)", "",
              "H2_pr in nmol/cm²/s; Faradaic efficiencies in %. Paper r² in brackets where "
              "reported (random forest; Tables 1 and 2).", ""]
        L += _co2r_table(m[m.reaction == "CO2R"]) + [""]
    L += ["## Files", "",
          "- `metrics.csv`: every feature set × model × validation scheme",
          "- `predictions.csv`: out-of-fold predictions for every run",
          "- `audit.md`, `audit.jsonl`: per-record checks", ""]
    (out / "report.md").write_text("\n".join(L))
