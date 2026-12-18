"""Per-surface adsorption energies from OCx24's computed table, aggregated per sample.

The processed tables ship three aggregates per adsorbate (mean, Wulff,
Boltzmann). This module rebuilds them from `comp_df_241022.csv` and adds the
spread over surfaces, so the descriptors can be aggregated differently.

Surface selection follows the authors (fairchem OCx `append_energies`): the
surfaces of the bulk that XRD matched to the sample if that bulk is in the
computed table, otherwise every surface of every bulk at the computed
composition nearest the XRF measurement. Each surface contributes one energy
per adsorbate: the DFT single point of the lowest-energy ML-relaxed
configuration (`{ads}_min_sp_e`).

Published-table bug: when the selected surfaces have no Wulff facet fractions
(or no cleavage energies), the authors' code means to fall back to the mean
energy but falls back to the standard deviation. Its loop over
min/mean/median/max/std leaves `mean_value` holding the last statistic.
`fallback="std"` imitates that and reproduces every published value;
`fallback="mean"`, the default, is the intended behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from d2k_loop.data.ocx24 import ADSORBATES, parse_composition

COMP_FILE = Path("computational_data") / "comp_df_241022.csv"
SURFACE_STATS = ("mean", "min", "p10", "median", "p90", "max", "std")
AGGREGATES = ("mean", "wulff", "boltz", *SURFACE_STATS[1:])
KB_EV = 8.61733326e-5  # Boltzmann constant, eV/K (the authors' value)
T_BOLTZ = 300.0  # K, the authors' temperature
DG_H_CORRECTION = 0.24  # eV: ΔG_H = ΔE_H + 0.24 (Nørskov et al. 2005)
HER_WINDOW = 0.2  # eV: |ΔG_H| counted as near the volcano top
VOLCANO = ("H_dg_absmin", "H_dg_frac")

_STAT_FNS = {"mean": np.mean, "min": np.min, "p10": lambda e: np.percentile(e, 10),
             "median": np.median, "p90": lambda e: np.percentile(e, 90), "max": np.max,
             "std": np.std}
_META = ("bulk_id", "slab_comp", "cleavage_energy", "facet_fraction_on_wulff_not_normalized")


def load_surfaces(root: str | Path) -> pd.DataFrame:
    """Read the computed table: one row per surface, with the columns used here.

    Adds `system`, the element string of `slab_comp` (e.g. "AgAu"), the key the
    authors use to find computed compositions for an XRF measurement.
    """
    path = Path(root) / COMP_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `d2k ocx24-fetch` (without --no-comp).")
    cols = [*_META, *(f"{a}_min_sp_e" for a in ADSORBATES)]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df["system"] = df["slab_comp"].str.split("-").str[::2].str.join("")
    return df


def _boltz(e: np.ndarray, ce: np.ndarray) -> float:
    """Adsorption energy weighted by the Boltzmann probability of the site and of the surface."""
    w = np.exp(-(e - e.min()) / (KB_EV * T_BOLTZ)) * np.exp(-(ce - ce.min()) / (KB_EV * T_BOLTZ))
    return float(np.sum(w * e) / np.sum(w))


def aggregate(entries: pd.DataFrame, adsorbate: str, fallback: str = "mean") -> dict:
    """Aggregates of one adsorbate's energy over a set of surfaces.

    Returns `{stat: value}` for AGGREGATES plus `wulff_fallback` and
    `boltz_fallback` flags (True when the Wulff or Boltzmann value is the
    fallback). Wulff facet fractions are renormalized within each bulk over
    the surfaces that have an energy, as the authors do.
    """
    if fallback not in ("mean", "std"):
        raise ValueError("fallback must be 'mean' (intended) or 'std' (as published)")
    col = f"{adsorbate}_min_sp_e"
    e = entries[col].dropna().to_numpy(float)
    if len(e) == 0:
        return {**{s: np.nan for s in AGGREGATES}, "wulff_fallback": True, "boltz_fallback": True}
    out = {s: float(_STAT_FNS[s](e)) for s in SURFACE_STATS}
    fb = out[fallback]

    w = entries[entries["facet_fraction_on_wulff_not_normalized"].notna()]
    frac = np.where(w[col].isna(), 0.0, w["facet_fraction_on_wulff_not_normalized"])
    total = pd.Series(frac, index=w.index).groupby(w["bulk_id"]).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0, frac / total, np.nan)
    keep = frac > 0
    out["wulff_fallback"] = not keep.any()
    out["wulff"] = (fb if out["wulff_fallback"]
                    else float(np.average(w[col].to_numpy(float)[keep], weights=frac[keep])))

    b = entries[entries[col].notna() & entries["cleavage_energy"].notna()]
    out["boltz_fallback"] = b.empty
    out["boltz"] = fb if b.empty else _boltz(b[col].to_numpy(float),
                                              b["cleavage_energy"].to_numpy(float))
    return out


def her_volcano(entries: pd.DataFrame) -> dict[str, float]:
    """Smallest |ΔG_H| over surfaces, and the fraction of surfaces with |ΔG_H| <= HER_WINDOW."""
    dg = (entries["H_min_sp_e"].dropna().to_numpy(float) + DG_H_CORRECTION)
    if len(dg) == 0:
        return {"H_dg_absmin": np.nan, "H_dg_frac": np.nan}
    return {"H_dg_absmin": float(np.abs(dg).min()),
            "H_dg_frac": float(np.mean(np.abs(dg) <= HER_WINDOW))}


def _features(entries: pd.DataFrame, adsorbates, fallback: str) -> dict:
    out: dict = {"n_surfaces": len(entries)}
    for a in adsorbates:
        for k, v in aggregate(entries, a, fallback).items():
            out[f"{a}_{k}"] = v
    if "H" in adsorbates:
        out.update(her_volcano(entries))
    return out


def sample_features(processed: pd.DataFrame, surfaces: pd.DataFrame,
                    adsorbates=ADSORBATES, *, fallback: str = "mean", at: str = "nearest",
                    k: int = 3) -> pd.DataFrame:
    """Surface aggregates for every row of a processed table (from `load_processed`).

    at="nearest": the authors' selection (XRD-matched bulk, else the published
    nearest computed composition). at="xrf": for samples without a matched
    bulk, an inverse-distance-weighted average of the features of the `k`
    computed compositions of the same system nearest the XRF composition
    (total-variation distance); an exact match uses that composition alone.

    Columns: `{ads}_{agg}` for AGGREGATES, `{ads}_wulff_fallback`,
    `{ads}_boltz_fallback`, the volcano terms when H is included,
    `n_surfaces`, `surface_source` ("bulk" or "composition") and
    `xrf_weights` (composition -> weight used; at="xrf" only).
    """
    if at not in ("nearest", "xrf"):
        raise ValueError("at must be 'nearest' or 'xrf'")
    adsorbates = tuple(adsorbates)
    systems = {"".join(c.split("-")[::2]) for c in processed["computational_comp_nearest_xrf"]}
    surf = surfaces[surfaces["system"].isin(systems)]
    by_bulk = dict(tuple(surf.groupby("bulk_id")))
    by_comp = dict(tuple(surf.groupby("slab_comp")))
    comps_by_system = surf.groupby("system")["slab_comp"].unique()
    cache: dict = {}

    def feats(key: tuple[str, str]) -> dict:
        if key not in cache:
            table = by_bulk if key[0] == "bulk" else by_comp
            cache[key] = _features(table[key[1]], adsorbates, fallback)
        return cache[key]

    rows = []
    for _, r in processed.iterrows():
        bulk = r.get("bulk_id")
        if isinstance(bulk, str) and bulk in by_bulk:
            rows.append({**feats(("bulk", bulk)), "surface_source": "bulk"})
            continue
        nearest = r["computational_comp_nearest_xrf"]
        if nearest not in by_comp:
            raise KeyError(f"{r['sample id']}: computed composition {nearest} not in the table")
        if at == "nearest":
            rows.append({**feats(("comp", nearest)), "surface_source": "composition"})
            continue
        xrf = r["xrf"].normalized()
        cands = comps_by_system["".join(nearest.split("-")[::2])]
        dist = np.array([xrf.distance(parse_composition(c).normalized()) for c in cands])
        order = np.argsort(dist)[:k]
        if dist[order[0]] < 1e-9:
            order = order[:1]
            w = np.ones(1)
        else:
            w = 1.0 / dist[order]
        w = w / w.sum()
        parts = [feats(("comp", cands[i])) for i in order]
        mixed = {}
        for col in parts[0]:
            vals = [p[col] for p in parts]
            mixed[col] = (any(vals) if col.endswith("_fallback")
                          else float(np.dot(w, np.asarray(vals, float))))
        mixed["xrf_weights"] = {str(cands[i]): round(float(wi), 4)
                                for i, wi in zip(order, w, strict=True)}
        rows.append({**mixed, "surface_source": "composition"})
    return pd.DataFrame(rows, index=processed.index)
